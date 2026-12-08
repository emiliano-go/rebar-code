"""Condition B: fine-tune the frozen base ON one codebase (harness-train).

The zero-training arm (codegen_eval.py cold/trainidx) showed the base is at
uniform on Python and the copy index carries all conditioning. This run
answers the second half of the question: what do the WEIGHTS absorb from the
codebase, and does it transfer to held-out files of the same project?

Same loop as xcode.py (one forward, CE on next symbol, model index off so
the weight signal is not confounded with the retrieval mechanism), but
starting from rebar8_v6_clean.pt with the full v6 arm and its trained gates.

Save format matches core.load_model exactly (v7: base + gate in one
state dict; the SFT loss never touches the gate, so its params stay at
the zero-init identity).

Run: python codegen_sft.py [--steps 2000] [--lr 6e-5]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "model"))
from core import PlainDataset, load_model  # noqa: E402

dev = "cuda"
VOCAB = 260
TRAIN = "/data/ornith-byte/plain/harness-train"
VAL = "/data/ornith-byte/plain/harness-val"
OUT = "/data/ornith-byte/runs/codegen_sft.pt"
CKPT = "/data/ornith-byte/rebar8_v6_clean.pt"


def forward_logits(model, ids):
    out = model(ids, ids_cpu=ids.cpu(), persistent_index=None)
    return (out[0] if isinstance(out, tuple) else out).float()


@torch.no_grad()
def val_ce(model, va, n=30, batch=8):
    tot, npos = 0.0, 0
    for i in range(0, min(n, len(va)), batch):
        idxs = list(range(i, min(i + batch, n)))
        ids = torch.from_numpy(
            np.stack([va[j][0] for j in idxs])).long().to(dev)
        lg = forward_logits(model, ids)
        tgt = ids[:, 1:].reshape(-1)
        is_byte = tgt < 256
        ce = F.cross_entropy(lg[:, :-1].reshape(-1, VOCAB), tgt,
                             reduction="none")
        tot += float(ce[is_byte].sum())
        npos += int(is_byte.sum())
    return tot / npos


def main():
    try:
        run()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--train", default=TRAIN)
    ap.add_argument("--val", default=VAL)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--init", default=CKPT)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    model, ck = load_model(a.init)
    for p in model.parameters():
        p.requires_grad_(True)
    model.train()

    tr = PlainDataset(a.train, seq_len=1024)
    va = PlainDataset(a.val, seq_len=1024)
    print(json.dumps({"stage": "start", "train_windows": len(tr),
                      "val_windows": len(va), "base_val_ce":
                      round(val_ce(model.eval(), va), 4)}), flush=True)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    n = len(tr)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        idxs = [int(rng.integers(0, n)) for _ in range(a.batch)]
        ids = torch.from_numpy(
            np.stack([tr[j][0] for j in idxs])).long().to(dev)
        lg = forward_logits(model, ids)
        tgt = ids[:, 1:].reshape(-1)
        loss = F.cross_entropy(lg[:, :-1].reshape(-1, VOCAB), tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 25 == 0:
            print(json.dumps({"stage": "train", "step": step,
                              "loss": round(float(loss), 4),
                              "elapsed_s": round(time.time() - t0, 1)}),
                  flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            model.eval()
            v = val_ce(model, va)
            model.train()
            print(json.dumps({"stage": "val", "step": step,
                              "val_ce_byte": round(v, 4)}), flush=True)
            torch.save({"model": model.state_dict(), "arm": "v6_full",
                        "gates": model.gates.values()
                        if hasattr(model, "gates") else {},
                        "steps": step, "val_ce": v}, a.out)
    print(json.dumps({"stage": "final", "steps": a.steps,
                      "elapsed_s": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
