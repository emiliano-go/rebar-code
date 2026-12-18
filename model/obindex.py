"""copyfix v2, context-aware multi-candidate retrieval for open-book code.

Measured defects this targets (fa open-book round, 06/12/26):
  1. WRONG PAGE: the v1 ByteIndex stores ONE continuation per 8-gram key,
     latest-wins. At style boundaries the venv (45k lines of pydantic
     docstrings) outnumbers the app 40:1, so the docstring-close followed
     by a bare 'def' beat the app's docstring-close followed by
     'safe_path', retrieval was style-blind.
  2. DRIFT AMPLIFICATION: once greedy decode leaves the book's rails, the
     trailing 8-gram still matches *somewhere* in 3 MB and the copy
     amplifies the mush instead of correcting it.

V2 mechanism:
  k-gram keys (k in {8,16,32}) via a mod-(2^61-1) rolling hash; up to C
  candidates per slot, each = (next byte, 16 bytes of PRE-CONTEXT); bulk
  stores are fully vectorized; retrieval scores every fingerprint-matched
  candidate by live pre-context byte equality and returns the best, so
  the copy follows the page that looks like the one being written.
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import core  # noqa: E402,F401  - the seam resolves the base and its paths

P = (1 << 61) - 1
B = 131
CTX_POW = None


def _ctx_pow(ctx, device):
    global CTX_POW
    if CTX_POW is None or CTX_POW.shape[0] != ctx or CTX_POW.device != torch.device(device):
        CTX_POW = torch.tensor([pow(B, ctx - 1 - i, P) for i in range(ctx)],
                               dtype=torch.long, device=device)
    return CTX_POW


def key_hashes(ids, k):
    """(B,T) byte ids -> (B,T) rolling hashes of the trailing k bytes.

    Position t covers ids[t-k+1 .. t]; early positions get a salted
    constant that can never equal a real key (real keys are < P and this
    salt is P-7... instead use -1 sentinel handled by fp checks).
    """
    Bn, T = ids.shape
    out = torch.full((Bn, T), -1, dtype=torch.long, device=ids.device)
    if T < k:
        return out
    u = ids.unfold(1, k, 1)                       # (B, T-k+1, k) oldest..newest
    pw = torch.tensor([pow(B, k - 1 - i, P) for i in range(k)],
                      dtype=torch.long, device=ids.device)
    out[:, k - 1:] = (u * pw).sum(-1) % P
    return out


def ctx_hashes(ctxs):
    """(n, ctx) byte rows -> (n,) 61-bit hash of the row."""
    pw = _ctx_pow(ctxs.shape[1], ctxs.device)
    return (ctxs * pw).sum(-1) % P


class ByteIndexV2:
    """k-gram key -> up to C candidates (next byte, pre-context), retrieved
    by live pre-context similarity. A candidate only hits when its stored
    fingerprint equals the queried key hash."""

    def __init__(self, table_bits=20, k=8, cands=4, ctx=16, device="cuda"):
        self.size = 1 << table_bits
        self.k = k
        self.cands = cands
        self.ctx = ctx
        self.device = device
        C = cands
        self.fp = torch.full((self.size, C), -1, dtype=torch.long, device=device)
        self.nb = torch.zeros(self.size, C, dtype=torch.long, device=device)
        self.cx = torch.zeros(self.size, C, ctx, dtype=torch.long, device=device)

    def store_bulk(self, keys, nbs, ctxs):
        """keys (n,), nbs (n,), ctxs (n, ctx). Vectorized bulk store.

        Candidates are distinct (key, NEXT BYTE) pairs, the natural
        granularity for style disambiguation: a key with two different
        continuations in two styles gets two candidates; the same pair
        seen again just refreshes its stored context (latest wins). Per
        hash slot the last C pairs survive.
        """
        n = keys.shape[0]
        if n == 0:
            return
        # stable lexicographic sort: by next byte, then by key, so identical
        # (key, nb) rows are adjacent in original order -> keep the LAST
        o1 = torch.argsort(nbs, stable=True)
        k1, c1, n1, x1 = keys[o1], nbs[o1], nbs[o1], ctxs[o1]
        o2 = torch.argsort(k1, stable=True)
        k2, c2, n2, x2 = k1[o2], n1[o2], n1[o2], x1[o2]
        new_sig = torch.zeros(n, dtype=torch.bool, device=keys.device)
        new_sig[:-1] = (k2[1:] != k2[:-1]) | (c2[1:] != c2[:-1])
        new_sig[-1] = True                     # keep the LAST of each run
        ks, cs, ns, xs = k2[new_sig], c2[new_sig], n2[new_sig], x2[new_sig]
        m = ks.shape[0]
        if m == 0:
            return
        slots = ks % self.size
        o = torch.argsort(slots, stable=True)
        sl, kk, nn, xx = slots[o], ks[o], ns[o], xs[o]
        # per-slot group ranks (0-based from group start)
        starts = torch.zeros(m, dtype=torch.bool, device=sl.device)
        starts[0] = True
        starts[1:] = sl[1:] != sl[:-1]
        gid = torch.cumsum(starts.long(), 0) - 1
        gsz = torch.bincount(gid, minlength=int(gid[-1]) + 1)
        # within-group index via searchsorted of group starts
        gstart_idx = torch.nonzero(starts, as_tuple=True)[0]
        within = torch.arange(m, device=sl.device) - gstart_idx[gid]
        # keep the LAST C pairs of each group; candidate pos from the end
        from_end = gsz[gid] - 1 - within
        keep = from_end < self.cands
        if not bool(keep.any()):
            return
        sl2, kk2, nn2, xx2 = sl[keep], kk[keep], nn[keep], xx[keep]
        pos = (self.cands - 1) - from_end[keep]
        self.fp[sl2, pos] = kk2
        self.nb[sl2, pos] = nn2
        self.cx[sl2, pos] = xx2

    def store_one(self, key, nb, ctx_row):
        """Single-row streaming store (generation path). Same (key, nb)
        refreshes the context; same key with a NEW next byte takes another
        candidate slot; a new key takes any free slot."""
        s = int(key % self.size)
        row = self.fp[s]
        m = (row == key).nonzero(as_tuple=True)[0]
        if m.numel() > 0:
            for c in m.tolist():
                if int(self.nb[s, c]) == nb:
                    self.cx[s, c] = ctx_row
                    return
            # same key, new next byte: prefer a free slot, else take the
            # first same-key slot
            free = (row == -1).nonzero(as_tuple=True)[0]
            c = int(free[0].item()) if free.numel() > 0 else int(m[0].item())
        else:
            free = (row == -1).nonzero(as_tuple=True)[0]
            if free.numel() > 0:
                c = int(free[0].item())
            else:
                c = int(getattr(self, "_rr", 0))
                self._rr = (c + 1) % self.cands
        self.fp[s, c] = key
        self.cx[s, c] = ctx_row
        self.nb[s, c] = nb

    def retrieve(self, keys, ctxs):
        """keys (n,), ctxs (n, ctx) -> (nb, hit, sim): best candidate's
        next byte, whether any fingerprint matched, chosen candidate's
        pre-context byte-equality score (0..ctx)."""
        n = keys.shape[0]
        dev = keys.device
        slots = keys % self.size
        fp = self.fp[slots]                                  # (n, C)
        hit = fp == keys.unsqueeze(1)                        # (n, C)
        # A live context can be shorter than self.ctx when the prompt is
        # shorter than k + ctx. The bytes that precede the key are the TAIL
        # of the stored context, so compare the rightmost columns instead of
        # requiring an exact width.
        width = min(ctxs.shape[1], self.ctx)
        stored = self.cx[slots][..., self.ctx - width:]     # (n, C, width)
        sims = (stored == ctxs[:, -width:].unsqueeze(1)).sum(-1)  # (n, C)
        sims = torch.where(hit, sims, torch.full_like(sims, -1))
        best = torch.argmax(sims, dim=1)                     # (n,)
        hit_any = hit.any(dim=1)
        best_sim = sims.gather(1, best.unsqueeze(1)).squeeze(1)
        best_sim = torch.where(hit_any, best_sim.clamp(min=0),
                               torch.zeros_like(best_sim))
        nb = self.nb[slots].gather(1, best.unsqueeze(1)).squeeze(1)
        return nb, hit_any, best_sim

    def occupancy(self):
        return int((self.fp != -1).sum().item())


def plain_dataset(train_dir, seq_len=1024):
    """The plain-corpus reader: textshards when present, else the local one.

    The base dropped ``textshards`` in its 08/12 restructure, but the
    retrieval index under ``REBAR_MODEL_DIR/plain`` is still written in that
    on-disk format. ``plainshards`` reads the same manifest/memmap layout, so
    the index path keeps working on a base that no longer ships the training
    reader.
    """
    try:
        import textshards
    except ImportError:
        from plainshards import PlainDataset
        return PlainDataset(train_dir, seq_len=seq_len)
    return textshards.PlainDataset(train_dir, seq_len=seq_len)


def prefill_v2(model, bidx, train_dir, batch=8, tile=None, reverse=False):
    """Stream a plain corpus through the index: keys stored at tile ends
    (causal within each window), contexts = the ctx bytes ending right
    where the key begins.

    reverse=True streams the corpus back-to-front, so for keys shared by
    the app and the framework the LAST stores are the app's - with the
    last-C eviction the app wins the contested slots instead of being
    evicted by the 28:1 framework volume.
    """
    tile = tile or model.tile
    k, ctx = bidx.k, bidx.ctx
    ds = plain_dataset(train_dir, seq_len=1024)
    n = len(ds)
    starts = list(range(0, n, batch))
    if reverse:
        starts = starts[::-1]
    for i in starts:
        j = min(i + batch, n)
        ids = torch.stack([torch.as_tensor(ds[t][0]) for t in range(i, j)]).to(bidx.device)
        B, T = ids.shape
        keys = key_hashes(ids, k)                            # (B,T)
        # context for key at position t: ids[t-k-ctx+1 .. t-k]
        pad = k + ctx
        if T > pad:
            body = ids.unfold(1, ctx, 1)                     # (B, T-ctx+1, ctx)
            for t0 in range(0, T, tile):
                t1 = min(t0 + tile, T)
                if t1 >= pad:
                    lo = max(t0, pad - 1)
                    # store keys at positions p = lo .. hi-2 (next byte p+1
                    # must exist inside the window)
                    hi = min(t1, T - 1) + 1
                    if hi - 1 <= lo:
                        continue
                    qk = keys[:, lo:hi - 1].reshape(-1)      # keys at p=lo..hi-2
                    nbv = ids[:, lo + 1:hi].reshape(-1)
                    # ctx rows for those p: bytes [p-k-ctx+1 .. p-k]
                    #   = body[:, p-pad+1]
                    crow = body[:, lo - pad + 1: hi - pad].reshape(-1, ctx)
                    bidx.store_bulk(qk, nbv, crow)
    return n
