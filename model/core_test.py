"""Core smoke test: the seam loads the new core and the core runs.

Proves, with no corpus and no big prefill:
  1. ``core.load_model(rebar8_v7.pt)`` loads base + TRAINED gate from one
     state dict;
  2. a v6-format checkpoint loads into the same model with the gate at
     its zero-init identity (the clean base);
  3. ``stream_hits`` (copyfix2 sub-chunk timing) hits a repeat that sits
     within one 64B tile — a hit the old tile-timing wrapper provably
     cannot see — and the gate + exact mixing run on those hits.

Runs on CPU by default so it never fights a training job for the GPU.
Run: venv python test_core.py
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import core  # noqa: E402

try:
    import copyfix as old  # noqa: E402  (the tile-timing wrapper, for contrast)
except ImportError:
    old = None  # copyfix lives under rebar/research; skip when absent

FAILS = []


def gate(name, ok, detail=None):
    print("%-46s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        print("    detail: %r" % (detail,))
        FAILS.append(name)


def main():
    dev = "cpu"

    m7, _ = core.load_model(core.V7_CKPT, dev=dev)
    gate("v7 checkpoint builds Rebar7", type(m7).__name__ == "Rebar7",
         type(m7).__name__)
    gw = float(m7.copy_gate.net[2].weight.abs().sum())
    gate("v7 checkpoint carries a trained gate", gw > 0.0, gw)

    m6, _ = core.load_model(core.V6_CKPT, dev=dev)
    gw6 = float(m6.copy_gate.net[2].weight.abs().sum())
    gate("v6 checkpoint leaves gate at identity", gw6 == 0.0, gw6)

    # Plant a 16-byte repeat 32 bytes after the first occurrence, BOTH
    # occurrences inside one 64B tile: only sub-chunk (streaming) timing
    # can retrieve the repeat, because tile timing stores at tile end.
    torch.manual_seed(0)
    ids = torch.randint(32, 120, (1, 256))
    ph = torch.randint(32, 120, (1, 16))
    ids[0, 64:80] = ph
    ids[0, 96:112] = ph

    bidx = core.ByteIndex(table_bits=16, device=dev)
    with torch.no_grad():
        hits_new, nbs = core.stream_hits(m7, ids, bidx)
    n_new = float(hits_new[0, 96:112].sum())

    gate("sub-chunk timing hits the within-tile repeat", n_new >= 8.0, n_new)
    if old is not None:
        bidx_old = old.ByteIndex(table_bits=16, device=dev)
        with torch.no_grad():
            hits_old, _ = old.stream_hits(m7, ids, bidx_old)
        n_old = float(hits_old[0, 96:112].sum())
        gate("tile timing cannot hit it (the old wrapper)", n_old == 0.0, n_old)
    else:
        print("%-46s skip (copyfix not importable)" % "old wrapper")

    g = core.load_gate(m7)
    with torch.no_grad():
        logits = m7(ids, ids_cpu=ids, persistent_index=None)[0]
        lp = torch.log_softmax(logits.float(), dim=-1)
        h = hits_new[:, :-1].reshape(-1, 1)
        nb = nbs[:, :-1].reshape(-1)
        gv = g(lp[:, :-1].reshape(-1, 260),
               m7.emb.weight[nb.clamp(0, 259)], h)
        mixed = core.mixed_log_probs(lp[:, :-1].reshape(-1, 260), nb, h, gv,
                                     targets=ids[:, 1:].reshape(-1))
    gate("gate output stays in (0, 1)",
         bool((gv > 0).all() and (gv < 1).all()), (float(gv.min()), float(gv.max())))
    gate("mixing is finite", bool(torch.isfinite(mixed).all()), None)
    gate("load_gate returns the model's own gate", g is m7.copy_gate, None)

    print("CORE-SMOKE %s" % ("ok" if not FAILS else "FAILED: %s" % FAILS))
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
