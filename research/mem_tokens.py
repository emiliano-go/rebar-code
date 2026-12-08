"""ARMT-style memory tokens for REBAR (the reach experiment, 06/12/26).

Closed measurements so far: widening the mask at inference destroys the copy
circuit; TRAINING with window=1024 + far curriculum leaves far-copy flat ~0.000
(widen_test.py) - matching the literature's state-size-vs-recall tradeoff
(Based, arxiv 2402.18668). The published fix family is segment-level
recurrence with trainable memory (RMT/ARMT, arxiv 2407.04841: 79.9%
single-fact recall at 50M tokens). This script builds and trains REBAR's
version of it, using v6's existing per-block `mem` hook (no change to v6.py
- every existing checkpoint stays bit-identical without a `mem` attached).

Mechanism (TileGist, one per block):
  state (B, M, d) carried tile -> tile, fresh per stream (learned init).
  WRITE (full-tile view): mem_out = mem_in + Xattn(q=Wq(mem_in),
      k=Wk(x), v=Wv(x))  - M queries over all 1024 tile positions; this is
      the only place in the architecture that sees a whole tile at once.
  READ (attention-visible): x = x + sigmoid(gate(-6)) * Xattn(q=Wq2(x),
      k=Wk2(mem_in), v=Wv2(mem_in)) - every byte row can attend to the M
      slots with NO window limit, so distant content arrives INSIDE the
      128-192B reach where circuits can use it.
  Gate starts at sigmoid(-6)~0.0025 (the CopyGate recipe): the model starts
  ~bit-identical and must learn to open the channel.

Battery is CROSS-TILE by design: src=64 in tile 0, dst=64+D in tile 1 for
D in {1000, 1300, 1600, 1900} - the memory channel is written at tile end
and read in the NEXT tile, so same-tile distances (400/800) cannot benefit
and are kept only as an unaffected-control (D=400).

Run: venv python mem_tokens.py --steps 1200
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "corpus"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "model"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "prover"))
# the gate-less base: the ARMT battery must not carry copy parameters
from core import Rebar6  # noqa: E402
from byte_agent.model import RMSNorm  # noqa: E402
from byte_agent.shards import TargetDataset  # noqa: E402

dev = "cuda"
CKPT = "/data/ornith-byte/rebar8_v6_clean.pt"
DS = ("length" if False else 0)  # placeholder to keep linters calm


class TileGist(nn.Module):
    """Per-block recurrent tile memory: write from the full tile, read into
    every byte row. Attached to Rebar6 as `.mem` (a ModuleList of these), the
    v6 tile loop calls apply(x, state, ids=ids) once per block per tile.

    Stability lessons of run 2 (gate -6: channel starved, ~0 gradient to the
    write/read params; gate 0: state->read->x->write feedback ran away to
    NaN inside ONE forward, mem_untrained CE 26.2): every projection takes
    an RMSNorm'd input (the backbone's own convention), the recurrent state
    is RMSNorm'd after every write so it cannot compound, and both attention
    outputs pass through out-projections. Read gate at -2 (sigmoid 0.12):
    alive gradients without the half-open noise floor."""

    def __init__(self, d=128, m=16, heads=4):
        super().__init__()
        self.d, self.m, self.h = d, m, heads
        self.hd = d // heads
        # write: state queries attend over the whole tile
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        # read: byte queries attend over the M memory slots
        self.rq = nn.Linear(d, d, bias=False)
        self.rk = nn.Linear(d, d, bias=False)
        self.rv = nn.Linear(d, d, bias=False)
        self.ro = nn.Linear(d, d, bias=False)
        self.wn, self.rn = RMSNorm(d), RMSNorm(d)
        self.sn = RMSNorm(d)
        self.init = nn.Parameter(torch.randn(m, d) * 0.02)
        self.gate = nn.Parameter(torch.tensor(-2.0))

    def apply(self, x, state, ids=None):
        B, T, _ = x.shape
        if state is None:
            state = self.init[None].expand(B, self.m, self.d)
        H, hd = self.h, self.hd
        # READ: rows see the carried memory (no window limit)
        q = self.rq(self.rn(x)).view(B, T, H, hd).transpose(1, 2)
        k = self.rk(state).view(B, self.m, H, hd).transpose(1, 2)
        v = self.rv(state).view(B, self.m, H, hd).transpose(1, 2)
        r = F.scaled_dot_product_attention(q, k, v)
        x = x + torch.sigmoid(self.gate) * self.ro(
            r.transpose(1, 2).reshape(B, T, self.d))
        # WRITE: the M state queries see the WHOLE tile (the only full-tile
        # view in the architecture); the state is normed after the update so
        # the recurrence cannot compound across tiles.
        xn = self.wn(x)
        mq = self.wq(state).view(B, self.m, H, hd).transpose(1, 2)
        mk = self.wk(xn).view(B, T, H, hd).transpose(1, 2)
        mv = self.wv(xn).view(B, T, H, hd).transpose(1, 2)
        w = F.scaled_dot_product_attention(mq, mk, mv)
        new_state = self.sn(state + self.wo(
            w.transpose(1, 2).reshape(B, self.m, self.d)))
        return x, new_state


def build(window, trainable, m=16, mem_layers=None):
    ck = torch.load(CKPT, map_location=dev, weights_only=False)
    kw = ck.get("arm_kw", dict(levels=4, gdn2=True, use_index=True,
                               exact_every=4, moe=True, zp=True))
    mod = Rebar6(d=128, layers=8, window=window, **kw).to(dev)
    missing, unexpected = mod.load_state_dict(ck["model"], strict=False)
    bad = [k for k in missing if "gates" not in k and "mem." not in k]
    assert not bad and not unexpected, (bad[:4], unexpected[:4])
    if hasattr(mod, "gates") and "gates" in ck:
        for n, v in ck["gates"].items():
            if n in mod.gates.names:
                mod.gates.open_(n, value=v)
    # attach the memory channel: mem None on a clean ckpt, so this is the
    # only thing that differs from the recorded baseline model. m=0 leaves
    # the model plain (the control arm: continued training, window 128,
    # no memory) - the v6 forward's mem hook stays inert.
    nl = len(mod.blocks) if mem_layers is None else mem_layers
    if m > 0:
        mod.mem = nn.ModuleList([TileGist(128, m) for _ in range(nl)]).to(dev)
    mod.train(trainable)
    for p in mod.parameters():
        p.requires_grad_(trainable)
    return mod


def battery(mod, D, n=16, seed=7, plen=64):
    """Far-copy exact at cue gap D, src=64 (tile 0) -> dst=64+D (tile 1 for
    D >= 896). Attention + memory only (persistent_index=None)."""
    rng = np.random.default_rng(seed + D)
    tr = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=2048)
    scores = []
    for i in range(n):
        ids = torch.as_tensor(tr[int(rng.integers(0, len(tr)))][0][:2048]).clone()
        ph = torch.randint(1, 255, (plen,), generator=torch.Generator().manual_seed(i + D))
        src, dst = 64, 64 + D
        ids[src:src + plen] = ph
        ids[dst:dst + plen] = ph
        x = ids[None].to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = mod(x, ids_cpu=x.cpu(), persistent_index=None)
        pred = lg[0, dst - 1: dst + plen - 1].argmax(-1).cpu()
        gold = ids[dst: dst + plen]
        scores.append(float((pred == gold).float().mean()))
    return round(float(np.mean(scores)), 4)


def natural_ce(mod, n=16, seed=3):
    rng = np.random.default_rng(seed)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=2048)
    tot, cnt = 0.0, 0
    for _ in range(n):
        ids = torch.as_tensor(va[int(rng.integers(0, len(va)))][0][:2048])
        x = ids[None].to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = mod(x, ids_cpu=x.cpu(), persistent_index=None)
        lp = F.log_softmax(lg[0, :-1].float(), -1)
        tot += float(-lp.gather(1, ids[1:, None].to(dev)).sum())
        cnt += ids.numel() - 1
    return round(tot / cnt, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--mem_lr", type=float, default=3e-4)
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="/data/ornith-byte/runs/rebar8_mem16.pt")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=2048)
    base = build(128, trainable=False, m=a.m)
    mem_mod = build(128, trainable=True, m=a.m)
    mem_p = list(mem_mod.mem.parameters()) if hasattr(mem_mod, "mem") else []
    mem_ids = {id(p) for p in mem_p}
    groups = [{"params": [p for p in mem_mod.parameters() if id(p) not in mem_ids],
               "lr": a.lr}]
    if mem_p:
        groups.append({"params": mem_p, "lr": a.mem_lr})
    opt = torch.optim.AdamW(groups, weight_decay=0.01)

    print(json.dumps({"stage": "baseline-attention-only"}), flush=True)
    for D in (1000, 1300, 1600, 1900, 400):
        print(json.dumps({"model": "base_w128", "D": D,
                          "exact": battery(base, D)}), flush=True)
    print(json.dumps({"model": "base_w128", "natural_ce": natural_ce(base)}),
          flush=True)
    print(json.dumps({"model": "mem_untrained",
                      "natural_ce": natural_ce(mem_mod)}), flush=True)

    t0 = time.time()
    for st in range(a.steps):
        ids = torch.stack([
            torch.as_tensor(tr[int(i)][0][:2048]) for i in rng.integers(0, len(tr), a.batch)
        ]).clone()
        if rng.random() < 0.35:
            # cross-tile far repeat: src early in tile 0, dst anywhere in tile 1
            ph = torch.randint(1, 255, (64,))
            src = int(rng.integers(8, 64))
            dst = int(np.exp(rng.uniform(np.log(1024), np.log(1936))))
            ids[0][src:src + 64] = ph
            ids[0][dst:dst + 64] = ph
        x = ids.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = mem_mod(x, ids_cpu=x.cpu(), persistent_index=None)
            loss = F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(),
                                   x[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        if not torch.isfinite(loss):
            print(json.dumps({"stage": "abort", "step": st,
                              "reason": "non-finite loss"}), flush=True)
            return
        torch.nn.utils.clip_grad_norm_(mem_mod.parameters(), 1.0)
        opt.step()
        if st % 25 == 0:
            has_mem = hasattr(mem_mod, "mem")
            gate0 = round(float(mem_mod.mem[0].gate), 3) if has_mem else None
            gm = None
            if has_mem and mem_mod.mem[0].gate.grad is not None:
                gm = round(float(mem_mod.mem[0].gate.grad), 6)
            print(json.dumps({"stage": "train", "step": st,
                              "loss": round(float(loss), 4),
                              "gate0": gate0,
                              "gate0_grad": gm,
                              "t": round(time.time() - t0)}), flush=True)
        if (st + 1) % 150 == 0:
            for D in (1000, 1300, 1600, 1900, 400):
                print(json.dumps({"stage": "eval", "step": st + 1, "model": "mem",
                                  "D": D, "exact": battery(mem_mod, D)}), flush=True)
            print(json.dumps({"stage": "eval", "step": st + 1, "model": "mem",
                              "natural_ce": natural_ce(mem_mod)}), flush=True)
    torch.save({"model": mem_mod.state_dict(), "window": 128,
                "steps": a.steps, "m": a.m,
                "arm_kw": torch.load(CKPT, map_location="cpu", weights_only=False)
                          .get("arm_kw", {})}, a.out)
    print(json.dumps({"stage": "final", "ckpt": a.out,
                      "t": round(time.time() - t0)}), flush=True)
    for D in (1000, 1300, 1600, 1900, 400):
        print(json.dumps({"model": "mem_final", "D": D,
                          "exact": battery(mem_mod, D)}), flush=True)
    print(json.dumps({"model": "mem_final",
                      "natural_ce": natural_ce(mem_mod)}), flush=True)


if __name__ == "__main__":
    main()
