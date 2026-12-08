"""Static-shape graphed decode loop.

Three changes over rebarloop.py, all shape-static so the step can be captured:

1. Ring-buffer KV. The attended set for byte p is exactly the last
   (128 + p % 64) bytes plus itself: the last 128 bytes of completed tiles and
   this tile so far concatenate into one contiguous run. So one 192-slot buffer
   per layer plus a validity mask replaces the per-byte torch.cat growth.
   Attention is order-invariant because RoPE is already inside the keys, so the
   ring order does not matter and no cat is needed: sinks live in slots 0..S-1
   and never move.
2. Bank as a fixed 64-slot buffer with a mask and round-robin overwrite. Bank
   attention is a softmax, so slot order is irrelevant and round-robin is
   equivalent to keeping the last 64.
3. One cos/sin per step instead of 16 (all layers share head_dim and theta),
   F.rms_norm instead of x*rsqrt(mean(x^2)+eps), a 16-byte byte tail instead of
   a growing ids list, and the pool skip-branch removed (it was a CPU sync and
   a mathematical no-op), so state is O(1) in context and the step is one
   permanent set of kernels.
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import (ByteIndex, Rebar5, Rebar6, Rebar7, RebarLoop,  # noqa: E402
                  TargetDataset)

dev = "cuda"
MASK64 = 0xFFFFFFFFFFFFFFFF
PHI = 0x9E3779B97F4A7C15


def rms(x, w, eps=1e-6):
    return F.rms_norm(x, (x.shape[-1],), w, eps)


class FastLoop:
    """One step() over B streams; every tensor shape is fixed."""

    def __init__(self, model, B=1, bank_cap=64, use_graph=False):
        m = model.eval()
        self.m, self.B, self.bank_cap = m, B, bank_cap
        blk0 = m.blocks[0]
        self.H, self.hd, self.S = blk0.h, blk0.hd, blk0.sinks
        self.L, self.d, self.tile = len(m.blocks), m.d, m.tile
        self.cap = self.S + 192          # sinks + (128 window + 64 current tile)
        self.reset()
        if use_graph:
            self.build_graph()

    def reset(self):
        m, B, S, H, hd, cap = self.m, self.B, self.S, self.H, self.hd, self.cap
        dt = m.emb.weight.dtype
        self.kbuf = [torch.zeros(B, H, cap, hd, device=dev) for _ in range(self.L)]
        self.vbuf = [torch.zeros(B, H, cap, hd, device=dev) for _ in range(self.L)]
        for li, blk in enumerate(m.blocks):
            self.kbuf[li][:, :, :S] = blk.sink_k.unsqueeze(0)
            self.vbuf[li][:, :, :S] = blk.sink_v.unsqueeze(0)
        self.mask = torch.zeros(1, 1, 1, cap, dtype=torch.bool, device=dev)
        self.mask[0, 0, 0, :S] = True
        self.offs = torch.arange(192, device=dev)
        self.zero_f = torch.zeros((), device=dev)
        self.bank = torch.zeros(B, self.bank_cap, self.d, device=dev)
        self.bank_bias = torch.full((1, 1, self.bank_cap), -1e9, device=dev)
        self.bank_n = 0
        self.mems = m.slow.fresh_mems(B, dev, dt) if m.slow else None
        self.read_vec = torch.zeros(B, self.d, device=dev)
        self.hs = torch.zeros(B, self.L, self.d, device=dev)
        self.tile_n = 0
        self.tile_idx = 0
        self.t = 0
        self.bidx = ByteIndex(table_bits=16, device=dev)
        self.tail = [[] for _ in range(B)]
        self.gates = ({n: m.gates.value(n) for n in m.gates.names}
                      if hasattr(m, "gates") else {})
        # preallocated step inputs: a graph reads these live on every replay
        self.byte_t = torch.zeros(B, dtype=torch.long, device=dev)
        self.nb_t = torch.zeros(B, dtype=torch.long, device=dev)
        self.hit_t = torch.zeros(B, 1, device=dev)
        self.slot_t = torch.zeros(1, dtype=torch.long, device=dev)
        self.cos_t = torch.zeros(1, 1, 1, hd // 2, device=dev, dtype=dt)
        self.sin_t = torch.zeros_like(self.cos_t)
        self.graph = None
        self.lp = None

    # ---- pieces ---------------------------------------------------------
    @staticmethod
    def _fold(bs):
        k = 0
        for b in bs:
            k = (k * 261 + (b + 1)) & MASK64
        return k - 2 ** 64 if k >= 2 ** 63 else k

    @staticmethod
    def _tag(k, sid):
        v = (k ^ (sid * PHI)) & MASK64
        return v - 2 ** 64 if v >= 2 ** 63 else v

    @staticmethod
    def _rope(x, cos, sin):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def _pool(self, x, li):
        """SharedPool.forward minus the skipped-expert branch.

        The original skips an expert when no row routed to it; that is a CPU
        sync (32 per byte) and it prevents graph capture. w_e is exactly 0 for
        an unselected expert, so out + 0 * (...) is the same value.
        """
        pool = self.m.pool
        probs = torch.softmax(pool.routers[li](x.float()), dim=-1)
        topv, topi = probs.topk(pool.k, dim=-1)
        topv = (topv / topv.sum(-1, keepdim=True)).to(x.dtype)
        out = torch.zeros_like(x)
        for e in range(pool.e):
            w_e = (topv * (topi == e).to(topv.dtype)).sum(-1, keepdim=True)
            hh = x @ pool.w1[e]
            half = hh.shape[-1] // 2
            act = F.silu(hh[..., :half]) * hh[..., half:]
            out = out + w_e * (act @ pool.w2[e])
        return out

    def _block(self, li, blk, x):
        """RebarBlock5 at T=1: gated bank, MLP always, gated pool on top."""
        gb = self.gates.get("bank", 0.0)
        gm = self.gates.get("moe", 0.0)
        B, H, hd = self.B, self.H, self.hd
        q, k, v = blk.qkv(rms(x, blk.n1.weight)).chunk(3, dim=-1)
        qn = self._rope(rms(q.view(B, H, hd), blk.q_norm.weight)[:, :, None],
                        self.cos_t, self.sin_t)
        kn = self._rope(rms(k.view(B, H, hd), blk.k_norm.weight)[:, :, None],
                        self.cos_t, self.sin_t)
        self.kbuf[li].index_copy_(2, self.slot_t, kn)
        self.vbuf[li].index_copy_(2, self.slot_t, v.view(B, H, 1, hd))
        y = F.scaled_dot_product_attention(qn, self.kbuf[li], self.vbuf[li],
                                          attn_mask=self.mask)
        x = x + blk.out(y.transpose(1, 2).reshape(B, 1, -1))
        if blk.exact:  # always on: an empty bank is zeros, and the
                       # -1e9 bias makes the attention uniform, so the
                       # term is exactly x + 0 before the first write
            qs = blk.sq(x)
            att = torch.softmax(qs @ self.bank.transpose(1, 2) + self.bank_bias, -1)
            x = x + gb * (torch.sigmoid(blk.sg(x)) * (att @ self.bank))
        x = x + blk.mlp(rms(x, blk.n2.weight))
        if self.m.pool is not None:
            x = x + gm * self._pool(x, li)
        return x

    def _fwd(self):
        """The whole per-byte tensor graph. Reads only state + step inputs."""
        m, B = self.m, self.B
        x = m.emb(self.byte_t[:, None])
        if m.slow is not None:
            x = x + self.read_vec[:, None, :]
        # n_passes > 1 is inference-time thinking in its only no-training form:
        # the same block stack is applied k times to the same hidden state with
        # the same tile KV, so a byte costs k forward passes and no parameter is
        # added. hs accumulates only on the last pass, so the bank sees exactly
        # the statistics it would with one pass. Default 1 is bit-identical.
        npass = int(getattr(m, "n_passes", 1))
        x0 = x
        for _p in range(npass):
            for li, blk in enumerate(m.blocks):
                x = self._block(li, blk, x)
                if _p == npass - 1:
                    self.hs[:, li] += x[:, 0].float()
            if _p != npass - 1:
                # Un-stabilised looping diverges (CE becomes NaN by two passes),
                # because each pass adds a residual and the norm compounds. Rescale
                # to the pre-loop magnitude so the passes can only change the
                # DIRECTION of the state, not its size -- the standard
                # norm-preserving iteration. Skipped when npass == 1, so single
                # pass stays bit-identical.
                nx = x.norm(dim=-1, keepdim=True)
                n0 = x0.norm(dim=-1, keepdim=True)
                x = x * (n0 / (nx + 1e-6))
        base_lp = F.log_softmax(F.linear(rms(x, m.norm.weight),
                                         m.emb.weight)[:, 0].float(), -1)
        live = self.hit_t.squeeze(-1) > 0
        if getattr(m, "copy_gate", None) is None:
            # Rebar6 arms have no in-model copy gate: the base distribution is
            # the whole answer, and mixing in a gate that does not exist would
            # silently invent a copy path the model never learned.
            return base_lp
        g = m.copy_gate(base_lp, m.emb(self.nb_t), self.hit_t).squeeze(-1)
        lp = base_lp + torch.where(live, torch.log1p(-g),
                                   torch.zeros_like(g))[:, None]
        rows = torch.arange(B, device=dev)
        # Gather from the DOWNSCALED lp, not base_lp. Taking base_lp leaves the
        # stored byte at its full probability and then adds g on top, so total
        # mass becomes 1 + g*p_nb (max 2.0): the copy path emitted mass up to
        # 1.92 and negative cross-entropy, which flattered every recall and
        # gain measured through this loop.
        cur = lp[rows, self.nb_t]
        mix = torch.logaddexp(cur, torch.log(g + 1e-45))
        return lp.scatter(1, self.nb_t[:, None],
                          torch.where(live, mix, cur)[:, None])

    def adopt(self, st, tail=None):
        """Continue from a prefill's state dict (v6.forward state_out=).

        The prefill keeps its state as contiguous tensors that grow; the loop
        keeps a 192-slot ring and a bank_cap-slot bank written round-robin.
        Same mathematics, different layout, so this maps one onto the other:

          * ring: prefill position p belongs in slot S + p % 192, and the ring
            holds the last 128 completed post-RoPE keys in order;
          * bank: the prefill appends every tile summary, the loop keeps the
            last bank_cap and overwrites slot n % bank_cap. Loading the last
            bank_cap rows into those slots leaves bank_n where the next write
            lands on the oldest one, which is what round-robin would have done;
          * mask: min(t, 128 + t % 64) preceding bytes, and at a tile-aligned
            join that is exactly the 128 the ring just received.

        A prefill state is tile-aligned by construction, so t % tile == 0 here.

        The per-byte index is not part of this state. A long prefill stores into
        persistent_index, not into the loop's ByteIndex, so after adopting the
        copy gate knows only the bytes generated since the join -- it cannot
        copy out of the prefill. That is a property of the index, not of the
        state handoff.
        """
        t = int(st["t"])
        if t % self.tile:
            raise ValueError(f"prefill state is not tile-aligned: "
                             f"t={t} tile={self.tile}")
        S = self.S
        for li, blk in enumerate(self.m.blocks):
            self.kbuf[li].zero_()
            self.vbuf[li].zero_()
            self.kbuf[li][:, :, :S] = blk.sink_k.unsqueeze(0)
            self.vbuf[li][:, :, :S] = blk.sink_v.unsqueeze(0)
            k, v = st["wbufs"][li]
            if k is not None and k.shape[2] > 0:
                n = k.shape[2]
                slots = (torch.arange(t - n, t, device=dev) % 192) + S
                self.kbuf[li].index_copy_(2, slots, k)
                self.vbuf[li].index_copy_(2, slots, v)
        self.mask.zero_()
        self.mask[0, 0, 0, :S] = True
        nprev = min(t, 128 + t % self.tile)
        self.mask[0, 0, 0, S:] = ((t - self.offs) % 192) <= nprev
        bank = st.get("bank")
        self.bank.zero_()
        self.bank_bias.fill_(-1e9)
        self.bank_n = 0
        if bank is not None and bank.shape[1] > 0:
            nb = bank.shape[1]
            keep = min(nb, self.bank_cap)
            rows = torch.arange(nb - keep, nb, device=dev)
            slots = rows % self.bank_cap
            self.bank[:, slots] = bank[:, -keep:]
            self.bank_bias[0, 0, slots] = 0.0
            self.bank_n = nb
        if st.get("read_vec") is not None:
            self.read_vec.copy_(st["read_vec"])
        if self.mems is not None and st.get("mems") is not None:
            for mine, theirs in zip(self.mems, st["mems"]):
                mine.copy_(theirs)
        self.tile_idx = int(st["tile_idx"])
        self.t = t
        self.tile_n = 0
        self.hs.zero_()
        self.tail = [list(tail or []) for _ in range(self.B)]
        return self

    def _boundary(self):
        m = self.m
        self.tile_n = 0
        if m.zp_w is not None:
            w = torch.softmax(m.zp_w, dim=0)
            z = sum(w[l] * self.hs[:, l] / self.tile for l in range(self.L))
        else:
            z = self.hs.mean(1) / self.tile
        z = torch.tanh(z)
        self.hs.zero_()
        slot = self.bank_n % self.bank_cap
        self.bank[:, slot] = z
        self.bank_bias[0, 0, slot] = 0.0
        self.bank_n += 1
        if m.slow is not None:
            self.read_vec.copy_(m.slow.step(z, self.mems, self.tile_idx))
        self.tile_idx += 1

    def build_graph(self):
        """Capture one step; shapes never change so one graph covers all t."""
        with torch.no_grad():
            self._capture()

    def _capture(self):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self.lp = self._fwd()
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.lp = self._fwd()
        self._clean()

    def _clean(self):
        """Zero the state AFTER capture, in place.

        Capture runs the step four times, so it dirties kbuf/vbuf/hs/read_vec.
        Everything must be zeroed in place: rebinding any of these tensors
        would move its address and the captured graph would write to memory
        nobody reads.
        """
        S = self.S
        for li, blk in enumerate(self.m.blocks):
            self.kbuf[li].zero_()
            self.vbuf[li].zero_()
            self.kbuf[li][:, :, :S] = blk.sink_k.unsqueeze(0)
            self.vbuf[li][:, :, :S] = blk.sink_v.unsqueeze(0)
        self.mask.zero_()
        self.mask[0, 0, 0, :S] = True
        self.bank.zero_()
        self.bank_bias.fill_(-1e9)
        self.hs.zero_()
        self.read_vec.zero_()
        if self.mems:
            for mem in self.mems:
                mem.zero_()
        self.bank_n = self.tile_n = self.tile_idx = self.t = 0
        self.tail = [[] for _ in range(self.B)]
        self.bidx = ByteIndex(table_bits=16, device=dev)

    # ---- the step -------------------------------------------------------
    @torch.no_grad()
    def step(self, bytes_, copy_on=True):
        m, t, B = self.m, self.t, self.B
        if isinstance(bytes_, int):
            bytes_ = [bytes_]
        for i, b in enumerate(bytes_):
            tail = self.tail[i]
            tail.append(b)
            if len(tail) > 16:
                del tail[0]

        if copy_on and t >= 15:
            sk = [self._tag(self._fold(self.tail[i][-16:-8]), i) for i in range(B)]
            sv = [self.tail[i][-8] for i in range(B)]
            self.bidx.store(torch.tensor(sk, device=dev),
                            torch.tensor(sv, device=dev))
        if copy_on and t >= 7:
            keys = [self._tag(self._fold(self.tail[i][-8:]), i) for i in range(B)]
            nb, hit = self.bidx.retrieve(torch.tensor(keys, device=dev))
        else:
            nb = torch.zeros(B, dtype=torch.long, device=dev)
            hit = torch.zeros(B, 1, device=dev)

        nprev = min(t, 128 + (t % 64))
        self.mask[0, 0, 0, self.S:] = ((t - self.offs) % 192) <= nprev
        inv = m.blocks[0].rope.inv
        freqs = torch.outer(torch.tensor([float(t)], device=dev), inv.to(dev))
        self.cos_t.copy_(freqs.cos().to(self.cos_t.dtype)[:, None, None, :])
        self.sin_t.copy_(freqs.sin().to(self.sin_t.dtype)[:, None, None, :])
        self.byte_t.copy_(torch.tensor(bytes_, device=dev))
        self.slot_t.fill_(self.S + (t % 192))
        self.nb_t.copy_(nb)
        self.hit_t.copy_(hit)

        if self.graph is not None:
            self.graph.replay()
            lp = self.lp
        else:
            lp = self._fwd()

        self.t += 1
        self.tile_n += 1
        if self.tile_n == self.tile:
            self._boundary()
        return lp


def load_model(path="/data/ornith-byte/rebar8_v7.pt"):
    ck = torch.load(path, map_location=dev, weights_only=False)
    # The checkpoint names its own architecture: Rebar6 arms carry `overrides`
    # and no arm_kw, Rebar7 arms carry arm_kw. Reading the arch from the file is
    # the difference between loading final_ts.pt and a KeyError.
    cls = {"Rebar6": Rebar6, "Rebar5": Rebar5, "Rebar7": Rebar7}.get(
        ck.get("arch", "Rebar7"), Rebar7)
    kw = dict(ck.get("arm_kw") or ck.get("overrides") or {})
    # tile is not a defaultable detail: it sets the exact-attention band
    # geometry, so a loader that guesses it wrong yields a model that is
    # confidently wrong (CE 12.5 vs a recorded 0.49) while still agreeing
    # with its own graphed decode path.
    # Geometry comes from the weights when the file does not record it. A
    # checkpoint that stores d but not heads would otherwise be built at the
    # default 8 heads -- head_dim 16 -- while its q_norm is 32 wide, and
    # load_state_dict fails on every attention tensor. head_dim is the width of
    # q_norm; heads is d / head_dim.
    sd = ck["model"]
    d_ck = int(sd["emb.weight"].shape[1]) if "emb.weight" in sd \
        else int(ck.get("d", 128))
    heads_ck = ck.get("heads")
    if heads_ck is None:
        head_dim = next((int(v.shape[0]) for k, v in sd.items()
                         if k.endswith("q_norm.weight")), 0)
        heads_ck = (d_ck // head_dim) if head_dim else 8
    layers_ck = ck.get("layers")
    if layers_ck is None:
        idxs = [int(k.split(".")[1]) for k in sd if k.startswith("blocks.")]
        layers_ck = (max(idxs) + 1) if idxs else 8
    model = cls(d=d_ck, layers=layers_ck,
                heads=heads_ck, tile=ck.get("tile", 1024),
                **kw).to(dev).eval()
    model.load_state_dict(sd)
    for n, v in ck.get("gates", {}).items():
        if n in model.gates.names:
            model.gates.open_(n, value=v)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--gen", type=int, default=32)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--graph", action="store_true")
    a = ap.parse_args()
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=1024)
    model = load_model()
    stream = torch.as_tensor(va[0][0])[:a.ctx].tolist()

    if a.verify:
        ref = RebarLoop(model)
        l1 = None
        for b in stream:
            l1 = ref.step(b)
        eg = FastLoop(model, 1)
        l2 = None
        for b in stream:
            l2 = eg.step(b)
        print(json.dumps({"stage": "verify_eager", "max_diff":
                          round(float((l2[0] - l1).abs().max()), 7)}), flush=True)
        if a.graph:
            gr = FastLoop(model, 1, use_graph=True)
            l3 = None
            for b in stream:
                l3 = gr.step(b)
            print(json.dumps({"stage": "verify_graph", "max_diff":
                              round(float((l3[0] - l1).abs().max()), 7)}),
                  flush=True)

    fl = FastLoop(model, 1, use_graph=a.graph)
    lp = None
    for b in stream:
        lp = fl.step(b)
    for _ in range(8):
        lp = fl.step([int(lp[0].argmax())])
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(a.gen):
        lp = fl.step([int(lp[0].argmax())])
    torch.cuda.synchronize()
    el = time.perf_counter() - t0
    print(json.dumps({"stage": "speed", "ctx": a.ctx, "graph": a.graph,
                      "step_ms": round(el * 1000 / a.gen, 2),
                      "bytes_per_s": round(a.gen / el, 1)}), flush=True)


if __name__ == "__main__":
    main()
