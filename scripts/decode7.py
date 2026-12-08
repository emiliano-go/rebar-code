"""REBAR v7 writes: autoregressive generation with the copy gate live.

Ported from rebar/decode7.py onto the codegen seam: the model loads through
core.load_model (a v7 checkpoint carries base + gate together), decoding
runs through core.decode (the streaming ByteIndex carries across steps, so
anything the model repeats from the prompt or from its own earlier output
can be written back verbatim through the gate). No KV cache -- the prefix
is recomputed every step, which is fine for demos of a few hundred bytes.

The graphed loop for longer runs is rebarloop_fast.FastLoop.

Usage: python decode7.py [--ckpt ...] [--corpus ...] [--gen_len 256] [--topk 0]
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "model"))
from core import TargetDataset, decode, load_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/rebar8_v7.pt")
    ap.add_argument("--corpus", default="/data/ornith-byte/targets/val-full")
    ap.add_argument("--prompt_doc", type=int, default=0)
    ap.add_argument("--prompt_len", type=int, default=128)
    ap.add_argument("--gen_len", type=int, default=256)
    ap.add_argument("--topk", type=int, default=0, help="0 = greedy")
    a = ap.parse_args()

    va = TargetDataset(a.corpus, seq_len=1024)
    model, _ck = load_model(a.ckpt)
    dev = next(model.parameters()).device
    prompt = torch.as_tensor(va[a.prompt_doc][0])[:a.prompt_len].clone()
    gen, hits = decode(model, prompt.to(dev), a.gen_len, topk=a.topk)

    def show(bs):
        return "".join(chr(b) if 32 <= b < 127 else f"[{b}]" for b in bs)

    print(json.dumps({"stage": "prompt", "text": show(prompt.tolist())}))
    print(json.dumps({"stage": "generated", "len": len(gen),
                      "copy_gate_hits_at_prediction_positions": hits,
                      "text": show(gen)}))
    p8 = {tuple(prompt.tolist()[i:i + 8])
          for i in range(len(prompt) - 7)}
    g8 = [tuple(gen[i:i + 8]) for i in range(len(gen) - 7)]
    n_overlap = sum(1 for g in g8 if g in p8)
    print(json.dumps({"stage": "stats",
                      "gen_8grams": len(g8),
                      "overlap_with_prompt": n_overlap,
                      "frac": round(n_overlap / max(1, len(g8)), 4)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
