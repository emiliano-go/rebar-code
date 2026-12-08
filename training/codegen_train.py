"""Train the codegen model on the code corpus, not on one project.

The branch measured its base at 5.4005 nats/byte on held-out code against a
uniform 5.545, and its 500-step SFT on 642 KB at 2.7945: the weights have
seen almost no Python, which is the gap, not the 3.1 M parameters.

This loop is the one that closes it. Same core, same seam, same window
reader as `codegen_sft.py`, with the four things a run of this length needs:
a real corpus, an epoch-shuffled sampler, a warmup-and-cosine schedule, and
checkpoints that carry the architecture so `core.load_model` rebuilds them.

Two measurements shaped the defaults. The step is launch-bound, not
compute-bound -- 0.34 s for 8 rows and 0.34 s for 16 at seq 512 -- so more
rows per launch is nearly free and the batch is as large as memory allows.
bf16 autocast is what makes 32 rows fit at seq 512: 160 MB/hour of code
against 86.

Run: python training/codegen_train.py [--steps 6000]
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, "model"))
from core import PlainDataset, load_model  # noqa: E402

VOCAB = 260
CKPT = "/data/ornith-byte/rebar8_v6_clean.pt"
TRAIN = "/data/ornith-byte/plain/code-train"
VAL = "/data/ornith-byte/plain/code-val"
OUT = "/data/ornith-byte/runs/codegen_big.pt"


def lr_at(pos, total, args):
    """Linear warmup, then cosine to a floor, over `pos` of `total` steps.

    A resumed leg passes its own span so the schedule anneals across the leg
    it is actually running, rather than across the steps before it.
    """
    if pos < args.warmup:
        return args.lr * (pos + 1) / max(1, args.warmup)
    span = max(1, total - args.warmup)
    t = min(1.0, (pos - args.warmup) / span)
    return args.lr * (args.min_lr + (1 - args.min_lr) * 0.5 * (1 + math.cos(math.pi * t)))


def loss_of(model, ids, amp):
    ctx = (torch.autocast("cuda", dtype=torch.bfloat16) if amp
           else torch.autocast("cuda", enabled=False))
    with ctx:
        out = model(ids, ids_cpu=ids.cpu(), persistent_index=None)
        lg = (out[0] if isinstance(out, tuple) else out).float()
        return F.cross_entropy(lg[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1)), lg


@torch.no_grad()
def val_ce(model, va, args, n=64):
    tot, npos = 0.0, 0
    model.eval()
    nv = min(n, len(va))
    for i in range(0, nv, 8):
        ids = torch.from_numpy(
            np.stack([va[j][0] for j in range(i, min(i + 8, nv))])).long().to("cuda")
        out = model(ids, ids_cpu=ids.cpu(), persistent_index=None)
        lg = (out[0] if isinstance(out, tuple) else out).float()
        tgt = ids[:, 1:].reshape(-1)
        is_byte = tgt < 256
        ce = F.cross_entropy(lg[:, :-1].reshape(-1, VOCAB), tgt, reduction="none")
        tot += float(ce[is_byte].sum())
        npos += int(is_byte.sum())
    model.train()
    return tot / npos


def save(path, model, ck, step, tokens, valce, opt=None):
    payload = {"model": model.state_dict(), "arm": ck.get("arm", "v6_full"),
               "gates": ck.get("gates", {}),
               "steps": step, "tokens_seen": tokens, "val_ce": valce}
    # core.load_model reads arm_kw with .get(..., default), so a present-but-None
    # key defeats the default and the checkpoint cannot be rebuilt. Only record
    # it when the source checkpoint actually carries one.
    if ck.get("arm_kw") is not None:
        payload["arm_kw"] = ck["arm_kw"]
    if opt is not None:
        payload["optimizer"] = opt.state_dict()
    torch.save(payload, path)


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--min_lr", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train", default=TRAIN)
    ap.add_argument("--val", default=VAL)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--log", default="/data/ornith-byte/runs/codegen_big.jsonl")
    ap.add_argument("--init", default=CKPT)
    ap.add_argument("--resume", default="")
    ap.add_argument("--restart", type=int, default=1,
                    help="schedule the resumed leg over its own span")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    model, ck = load_model(a.resume or a.init)
    for p in model.parameters():
        p.requires_grad_(True)
    model.train().to("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01,
                            betas=(0.9, 0.95))
    tr = PlainDataset(a.train, seq_len=a.seq)
    va = PlainDataset(a.val, seq_len=a.seq)
    step0, tok0 = 0, 0
    if a.resume and os.path.exists(a.resume):
        st = torch.load(a.resume, map_location="cuda", weights_only=False)
        if "optimizer" in st:
            opt.load_state_dict(st["optimizer"])
        step0 = int(st.get("steps", 0))
        tok0 = int(st.get("tokens_seen", 0))

    log = open(a.log, "a", buffering=1)
    log.write(json.dumps({"stage": "start", "train_windows": len(tr),
                          "val_windows": len(va), "batch": a.batch, "seq": a.seq,
                          "steps": a.steps, "resume_from": step0,
                          "base_val_ce": round(val_ce(model, va, a), 4)}) + "\n")
    print(log.name, flush=True)

    order = rng.permutation(len(tr))
    cursor = 0
    t0 = time.time()
    ema = None
    base = step0 if a.restart else 0
    for step in range(step0, a.steps):
        if cursor + a.batch > len(order):
            order = rng.permutation(len(tr))
            cursor = 0
        idxs = order[cursor:cursor + a.batch]
        cursor += a.batch
        ids = torch.from_numpy(np.stack([tr[int(j)][0] for j in idxs])).long().to("cuda")
        lr = lr_at(step - base, a.steps - base, a)
        for g in opt.param_groups:
            g["lr"] = lr
        loss, _ = loss_of(model, ids, bool(a.amp))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        tokens = tok0 + (step + 1 - step0) * a.batch * a.seq
        l = float(loss.detach())
        ema = l if ema is None else 0.95 * ema + 0.05 * l
        if (step + 1) % 25 == 0:
            log.write(json.dumps({"stage": "train", "step": step + 1,
                                  "loss": round(l, 4), "ema": round(ema, 4),
                                  "lr": float("%.2e" % lr),
                                  "mb": round(tokens / 1e6, 1),
                                  "elapsed_s": round(time.time() - t0, 1),
                                  "mb_per_hour": round(tokens / 1e6 /
                                                       max(1e-9, time.time() - t0) * 3600, 1)}) + "\n")
        if (step + 1) % a.eval_every == 0 or (step + 1) == a.steps:
            v = val_ce(model, va, a)
            log.write(json.dumps({"stage": "val", "step": step + 1,
                                  "val_ce_byte": round(v, 4),
                                  "mb": round(tokens / 1e6, 1)}) + "\n")
            save(a.out, model, ck, step + 1, tokens, v, opt)
        elif (step + 1) % a.save_every == 0:
            save(a.out, model, ck, step + 1, tokens, None, opt)
    final = val_ce(model, va, a)
    log.write(json.dumps({"stage": "final", "step": a.steps,
                          "val_ce_byte": round(final, 4),
                          "elapsed_s": round(time.time() - t0, 1),
                          "mb": round(tokens / 1e6, 1)}) + "\n")
    save(a.out, model, ck, a.steps, tokens, final, opt)


if __name__ == "__main__":
    try:
        run()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        raise
