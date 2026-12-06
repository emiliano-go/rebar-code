"""Codebase conditioning eval: can the frozen model produce code FOR a
specific codebase given that codebase?

Three modes over the held-out harness-val windows (files the model has never
seen, from the same project as the conditioning corpus):

  cold      frozen base model alone (domain-shift baseline; the v6 organ
            index is off, matching xcode.py's forward)
  trainidx  ByteIndex prefilled with the ENTIRE train corpus (642 KB), queried
            retrieve-only while scoring val bytes: pure "based on said
            codebase" conditioning, no val leakage into the index
  streamidx the same prefilled index PLUS val bytes stored in-stream while
            scoring: the realistic autocomplete setting

Metrics per mode: nats/byte, hit rate, CE at hits, CE at misses, and copy
precision (stored byte == true next byte at hits). Probes add per-probe CE on
the completion target under each mode, and greedy samples for eyeballing.

Run: python codegen_eval.py [--ckpt ...] [--sft] [--samples]
"""
import argparse
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
from textshards import PlainDataset  # noqa: E402
from copyfix import ByteIndex, CopyGate, stream_hits, mixed_log_probs  # noqa: E402
from runcopyfix import load_model  # noqa: E402

dev = "cuda"
TABLE_BITS = 21          # 2M slots for ~640K train 8-grams: no overwrite loss
GATE_CKPT = "/data/ornith-byte/loom8_copygate.pt"
TRAIN = "/data/ornith-byte/plain/harness-train"
VAL = "/data/ornith-byte/plain/harness-val"
PROBES = "/data/ornith-byte/plain/harness-probes.json"


def forward_logits(model, ids):
    out = model(ids, ids_cpu=ids.cpu(), persistent_index=None)
    lg = out[0] if isinstance(out, tuple) else out
    return lg.float()


def retrieve_hits(model, ids, bidx, tile=None):
    """stream_hits without storing: query a prefilled index only."""
    tile = tile or model.tile
    B, T = ids.shape
    keys = model.pack_keys(ids)
    hits = torch.zeros(B, T, device=ids.device)
    nbs = torch.zeros(B, T, dtype=torch.long, device=ids.device)
    for t0 in range(0, T, tile):
        t1 = min(t0 + tile, T)
        nb, hit = bidx.retrieve(keys[:, t0:t1].reshape(-1))
        tl = t1 - t0
        hits[:, t0:t1] = hit.view(B, tl)
        nbs[:, t0:t1] = nb.view(B, tl)
    return hits, nbs


@torch.no_grad()
def window_metrics(model, emb, gate, ids, bidx, mode):
    """One window -> per-byte CE stats under a mode."""
    ids = ids.to(dev)
    logits = forward_logits(model, ids)
    if mode == "cold":
        h = torch.zeros(1, ids.shape[1])
        nb = torch.zeros(1, ids.shape[1], dtype=torch.long)
    elif mode == "trainidx":
        h, nb = retrieve_hits(model, ids, bidx)
    else:
        h, nb = stream_hits(model, ids, bidx)
    lg = logits[:, :-1].reshape(-1, 260)
    tgt = ids[:, 1:].reshape(-1)
    h = h[:, :-1].reshape(-1, 1).to(dev)
    nb = nb[:, :-1].reshape(-1).to(dev)
    base_lp = F.log_softmax(lg, dim=-1)
    g = gate(base_lp, emb[nb.clamp(0, 259)], h) if mode != "cold" \
        else torch.zeros_like(h)
    lp_t = mixed_log_probs(lg, nb, h, g, targets=tgt)
    is_byte = tgt < 256
    ce = -lp_t[is_byte]
    hit = (h.squeeze(-1) > 0) & is_byte
    prec = (nb[is_byte] == tgt[is_byte])
    return {"n": int(is_byte.sum()), "ce": float(ce.mean()),
            "n_hit": int(hit.sum()),
            "hit_ce": float(-lp_t[hit].mean()) if hit.any() else None,
            "miss_ce": float(-lp_t[is_byte & ~hit].mean())
            if (~hit).any() else None,
            "copy_prec": float(prec[hit[is_byte]].float().mean())
            if hit.any() else None}


@torch.no_grad()
def prefill(model, bidx, train_dir, batch=8):
    ds = PlainDataset(train_dir, seq_len=1024)
    for i in range(0, len(ds), batch):
        idxs = list(range(i, min(i + batch, len(ds))))
        ids = torch.from_numpy(
            np.stack([ds[j][0] for j in idxs])).long().to(dev)
        stream_hits(model, ids, bidx)
    return len(ds)


@torch.no_grad()
def probe_ce(model, emb, gate, bidx, prefix, target, mode):
    """CE over the completion target given the prefix as context."""
    seq = torch.tensor([257] + list(prefix) + list(target),
                       dtype=torch.long, device=dev)[None]
    lo = 1 + len(prefix)                    # first target position
    logits = forward_logits(model, seq)
    if mode == "cold":
        h = torch.zeros(1, seq.shape[1], device=dev)
        nb = torch.zeros(1, seq.shape[1], dtype=torch.long, device=dev)
    elif mode == "trainidx":
        h, nb = retrieve_hits(model, seq, bidx)
    else:
        h, nb = stream_hits(model, seq, bidx)
    lg = logits[:, lo - 1:-1].reshape(-1, 260)
    tgt = seq[:, lo:].reshape(-1)
    h = h[:, lo - 1:-1].reshape(-1, 1)
    nb = nb[:, lo - 1:-1].reshape(-1)
    base_lp = F.log_softmax(lg, dim=-1)
    g = gate(base_lp, emb[nb.clamp(0, 259)], h) if mode != "cold" \
        else torch.zeros_like(h)
    lp_t = mixed_log_probs(lg, nb, h, g, targets=tgt)
    return float(-lp_t.mean())


@torch.no_grad()
def greedy_sample(model, emb, gate, bidx, prefix, n_bytes=220, mode="trainidx"):
    """Byte-by-byte argmax continuation; retrieval refreshed each step."""
    ctx = [257] + list(prefix)
    out = []
    for _ in range(n_bytes):
        seq = torch.tensor(ctx[-1024:], dtype=torch.long, device=dev)[None]
        logits = forward_logits(model, seq)
        if mode == "cold":
            h = torch.zeros(1, seq.shape[1], device=dev)
            nb = torch.zeros(1, seq.shape[1], dtype=torch.long, device=dev)
        else:
            h, nb = retrieve_hits(model, seq, bidx)
        lg = logits[:, -1].reshape(1, 260)
        hh = h[:, -1].reshape(1, 1)
        nn_ = nb[:, -1]
        base_lp = F.log_softmax(lg, dim=-1)
        g = gate(base_lp, emb[nn_.clamp(0, 259)], hh) if mode != "cold" \
            else torch.zeros_like(hh)
        # argmax of the exact mixture
        p = (1 - g * hh) * base_lp.exp()
        if hh.item() > 0 and mode != "cold":
            p[0, nn_.clamp(0, 259)] += float(g * hh)
        b = int(p.argmax(1).item())
        if b >= 256:
            break
        ctx.append(b)
        out.append(b)
    return bytes(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/loom8_v6_clean.pt")
    ap.add_argument("--modes", default="cold,trainidx,streamidx")
    ap.add_argument("--samples", action="store_true")
    ap.add_argument("--train", default=TRAIN)
    ap.add_argument("--val", default=VAL)
    ap.add_argument("--probes", default=PROBES)
    ap.add_argument("--sample_tag", default="train")
    ap.add_argument("--sample_n", type=int, default=1)
    ap.add_argument("--sample_len", type=int, default=220)
    a = ap.parse_args()

    model, ck = load_model(a.ckpt)
    model.eval()
    emb = model.emb.weight.detach()
    gate = CopyGate(d_emb=128).to(dev)
    gate.load_state_dict(torch.load(GATE_CKPT, map_location=dev,
                                    weights_only=False)["gate"])
    gate.eval()

    bidx = ByteIndex(table_bits=TABLE_BITS, device=dev)
    n_train = prefill(model, bidx, a.train)
    va = PlainDataset(a.val, seq_len=1024)
    print(json.dumps({"stage": "setup", "train_windows": n_train,
                      "val_windows": len(va), "ckpt": a.ckpt}), flush=True)

    for mode in a.modes.split(","):
        tot = {"n": 0, "ce": 0.0, "n_hit": 0, "hit_ce": 0.0, "miss_ce": 0.0,
               "prec_n": 0, "prec": 0.0}
        for i in range(len(va)):
            ids = torch.as_tensor(va[i][0])[None]
            m = window_metrics(model, emb, gate, ids,
                               bidx if mode != "cold" else None, mode)
            tot["n"] += m["n"]
            tot["ce"] += m["ce"] * m["n"]
            tot["n_hit"] += m["n_hit"]
            if m["hit_ce"] is not None:
                tot["hit_ce"] += m["hit_ce"] * m["n_hit"]
            if m["miss_ce"] is not None:
                tot["miss_ce"] += m["miss_ce"] * (m["n"] - m["n_hit"])
            if m["copy_prec"] is not None:
                tot["prec_n"] += m["n_hit"]
                tot["prec"] += m["copy_prec"] * m["n_hit"]
        n, nh = tot["n"], tot["n_hit"]
        rec = {"stage": "val", "mode": mode,
               "nats_per_byte": round(tot["ce"] / n, 4),
               "bits_per_byte": round(tot["ce"] / n / 0.6931, 4),
               "hit_rate": round(nh / n, 4),
               "ce_at_hit": round(tot["hit_ce"] / nh, 4) if nh else None,
               "ce_at_miss": round(tot["miss_ce"] / (n - nh), 4)
               if n - nh else None,
               "copy_precision": round(tot["prec"] / tot["prec_n"], 4)
               if tot["prec_n"] else None}
        print(json.dumps(rec), flush=True)

    probes = json.load(open(a.probes))
    for tag in probes:
        for p in probes[tag]:
            row = {"stage": "probe", "set": tag, "name": p["name"]}
            for mode in a.modes.split(","):
                row[mode] = round(probe_ce(model, emb, gate,
                                           bidx if mode != "cold" else None,
                                           p["prefix"].encode(),
                                           p["target"].encode(), mode), 4)
            print(json.dumps(row), flush=True)

    if a.samples:
        for p in probes.get(a.sample_tag, [])[:a.sample_n]:
            for mode in (m for m in a.modes.split(",") if m in ("cold",
                                                                "trainidx")):
                s = greedy_sample(model, emb, gate,
                                  bidx if mode != "cold" else None,
                                  p["prefix"].encode(), a.sample_len, mode)
                print(json.dumps({"stage": "sample", "set": a.sample_tag,
                                  "mode": mode,
                                  "name": p["name"], "text": s.decode(
                                      errors="replace")[:600]}), flush=True)


if __name__ == "__main__":
    main()
