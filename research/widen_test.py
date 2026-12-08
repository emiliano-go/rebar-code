"""Can attention reach be TRAINED higher? (the 06/12 codegen question)

Prior measurement: widening the mask at INFERENCE destroys the copy circuit
(0.688 -> 0.000 at 120 B), and 2,000 training steps at distance 800 with
window=128 produced 0.000 - the limit was neither training volume nor the tile
join. What was never measured: training WITH the wide window, so the weights
adapt to it. This script does exactly that.

Design:
  base  = Rebar6 window=128, frozen, rebar8_v6_clean.pt (the recorded circuit)
  wide  = Rebar6 window=1024, same weights, ALL params trainable, lr 3e-5
  streams = 2048 B (supertile forward; rows see anchor-1024 back, so a row in
            tile 1 can see tile 0 start -> distance ~1600 is visible)
  curriculum (per step, batch 4):
    35%: stream 0 gets a 64 B random phrase planted at src in [8,64) and dst
         log-uniform in [src+128, 1900]  (covers the 800/1600 gaps that were
         0.000 at window=128)
    65% natural.
  loss = plain CE over all bytes (no gate, no ByteIndex: this is about the
         BASE attention, retrieval stays out of it).

Battery (attention only, persistent_index=None, no ByteIndex):
  for D in {120, 400, 800, 1600}: 16 streams, phrase at src=64, dst=64+D;
  exact = mean over the 64 second-occurrence positions of
          argmax(logits[:, t]) == ids[:, t+1]
  control: natural CE on 16 unplanted streams - widening must not wreck it.

Run: venv python widen_test.py --steps 1200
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
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "corpus"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "model"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "prover"))
# the gate-less base: this battery must not carry copy parameters
from core import Rebar6  # noqa: E402
from byte_agent.shards import TargetDataset  # noqa: E402

dev = "cuda"
CKPT = "/data/ornith-byte/rebar8_v6_clean.pt"


def build(window, trainable):
    ck = torch.load(CKPT, map_location=dev, weights_only=False)
    kw = ck.get("arm_kw", dict(levels=4, gdn2=True, use_index=True,
                               exact_every=4, moe=True, zp=True))
    m = Rebar6(d=128, layers=8, window=window, **kw).to(dev)
    missing, unexpected = m.load_state_dict(ck["model"], strict=False)
    bad = [k for k in missing if "gates" not in k]
    assert not bad and not unexpected, (bad[:4], unexpected[:4])
    if hasattr(m, "gates") and "gates" in ck:
        for n, v in ck["gates"].items():
            if n in m.gates.names:
                m.gates.open_(n, value=v)
    m.train(trainable)
    for p in m.parameters():
        p.requires_grad_(trainable)
    return m


def battery(m, D, n=16, seed=7):
    """Attention-only far-copy exact-match at cue gap D (no index, no gate)."""
    rng = np.random.default_rng(seed + D)
    tr = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=2048)
    scores = []
    for i in range(n):
        ids = torch.as_tensor(tr[int(rng.integers(0, len(tr)))][0][:2048]).clone()
        ph = torch.randint(1, 255, (64,), generator=torch.Generator().manual_seed(i + D))
        src, dst = 64, 64 + D
        ids[src:src + 64] = ph
        ids[dst:dst + 64] = ph
        x = ids[None].to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = m(x, ids_cpu=x.cpu(), persistent_index=None)
        pred = lg[0, dst - 1: dst + 63].argmax(-1).cpu()
        gold = ids[dst: dst + 64]
        scores.append(float((pred == gold).float().mean()))
    return round(float(np.mean(scores)), 4)


def natural_ce(m, n=16, seed=3):
    rng = np.random.default_rng(seed)
    va = TargetDataset("/data/ornith-byte/targets/val-full", seq_len=2048)
    tot, cnt = 0.0, 0
    for _ in range(n):
        ids = torch.as_tensor(va[int(rng.integers(0, len(va)))][0][:2048])
        x = ids[None].to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = m(x, ids_cpu=x.cpu(), persistent_index=None)
        lp = F.log_softmax(lg[0, :-1].float(), -1)
        tot += float(-lp.gather(1, ids[1:, None].to(dev)).sum())
        cnt += ids.numel() - 1
    return round(tot / cnt, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="/data/ornith-byte/runs/rebar8_wide1024.pt")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    tr = TargetDataset("/data/ornith-byte/targets/train-full", seq_len=2048)
    base = build(128, trainable=False)
    wide = build(1024, trainable=True)
    opt = torch.optim.AdamW(wide.parameters(), lr=a.lr, weight_decay=0.01)

    print(json.dumps({"stage": "baseline-base"}), flush=True)
    for D in (120, 400, 800, 1600):
        print(json.dumps({"model": "base_w128", "D": D, "exact": battery(base, D)}), flush=True)
    print(json.dumps({"model": "base_w128", "natural_ce": natural_ce(base)}), flush=True)
    for D in (120, 400, 800, 1600):
        print(json.dumps({"model": "wide_w1024_untrained", "D": D, "exact": battery(wide, D)}), flush=True)
    print(json.dumps({"model": "wide_w1024_untrained", "natural_ce": natural_ce(wide)}), flush=True)

    t0 = time.time()
    for st in range(a.steps):
        ids = torch.stack([
            torch.as_tensor(tr[int(i)][0][:2048]) for i in rng.integers(0, len(tr), a.batch)
        ]).clone()
        if rng.random() < 0.35:
            ph = torch.randint(1, 255, (64,))
            src = int(rng.integers(8, 64))
            dst = int(np.exp(rng.uniform(np.log(src + 128), np.log(1900))))
            ids[0][src:src + 64] = ph
            ids[0][dst:dst + 64] = ph
        x = ids.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = wide(x, ids_cpu=x.cpu(), persistent_index=None)
            loss = F.cross_entropy(lg[:, :-1].reshape(-1, 260).float(),
                                   x[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wide.parameters(), 1.0)
        opt.step()
        if st % 25 == 0:
            print(json.dumps({"stage": "train", "step": st,
                              "loss": round(float(loss), 4),
                              "t": round(time.time() - t0)}), flush=True)
        if (st + 1) % 150 == 0:
            for D in (120, 400, 800, 1600):
                print(json.dumps({"stage": "eval", "step": st + 1, "model": "wide",
                                 "D": D, "exact": battery(wide, D)}), flush=True)
            print(json.dumps({"stage": "eval", "step": st + 1, "model": "wide",
                             "natural_ce": natural_ce(wide)}), flush=True)
    torch.save({"model": wide.state_dict(), "window": 1024, "steps": a.steps,
                "arm_kw": torch.load(CKPT, map_location="cpu", weights_only=False)
                          .get("arm_kw", {})}, a.out)
    print(json.dumps({"stage": "final", "ckpt": a.out,
                      "t": round(time.time() - t0)}), flush=True)
    for D in (120, 400, 800, 1600):
        print(json.dumps({"model": "wide_final", "D": D, "exact": battery(wide, D)}), flush=True)
    print(json.dumps({"model": "wide_final", "natural_ce": natural_ce(wide)}), flush=True)


if __name__ == "__main__":
    main()
