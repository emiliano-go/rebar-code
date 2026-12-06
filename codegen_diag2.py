"""Open-book exam v2: ByteIndexV2 (context-aware, multi-candidate) retrieval
driving greedy generation of the four NEW fastapi endpoints.

Compares against the v1 measured baselines (06/12/26):
  v1 full book + trained gate: 58% hits -> mush
  v1 full book + gate 0.9:    98.8% hits -> degenerate verbatim loops
  v1 app-only book:           7.7% hits -> mush

V2 candidate selection is context-scored, so at style boundaries the copy
should follow the page that looks like the one being written.
"""
import argparse
import json
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/codegen")

import runcopyfix
from copyfix import CopyGate, mixed_log_probs
from obindex import ByteIndexV2, key_hashes, prefill_v2

CKPT = "/data/ornith-byte/runs/codegen_sft.pt"
GATE = "/data/ornith-byte/loom8_copygate.pt"
TRAIN = "/data/ornith-byte/plain/fa-full"
PROBES = "/data/ornith-byte/plain/fa-probes.json"
DEV = "cuda"


def load_gate(dev):
    g = CopyGate().to(dev)
    g.load_state_dict(torch.load(GATE, map_location=dev,
                                 weights_only=False)["gate"])
    g.eval()
    return g


def query_last(ix, seq):
    """Key + live context for the trailing k bytes of seq (1-D long tensor)."""
    k, ctx = ix.k, ix.ctx
    T = seq.shape[0]
    if T < k + 1:
        return None, None
    key = key_hashes(seq[-k:].unsqueeze(0), k)[0, -1]
    if T - k - ctx < 0:
        crow = torch.zeros(ctx, dtype=torch.long, device=seq.device)
    else:
        crow = seq[T - k - ctx:T - k]
    return key, crow


def greedy_sample_v2(model, gate, emb, ix, prefix, n, log=None, logn=40):
    """Greedy decode n bytes from prefix with V2 retrieval + gate mixing.
    No self-store: the book stays the book."""
    seq = prefix.clone()
    stats = {"steps": 0, "hits": 0, "followed": 0, "sims": []}
    trace = []
    for step in range(n):
        ids = seq.unsqueeze(0)
        with torch.no_grad():
            lg, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=None)
        lp = F.log_softmax(lg[0, -1].float(), dim=-1)          # (260,)
        key, crow = query_last(ix, seq)
        if key is None:
            nxt = int(torch.argmax(lp))
            seq = torch.cat([seq, torch.tensor([nxt], device=seq.device)])
            stats["steps"] += 1
            continue
        nb, hit, sim = ix.retrieve(key.unsqueeze(0), crow.unsqueeze(0))
        nb, hit, sim = int(nb[0]), bool(hit[0]), int(sim[0])
        with torch.no_grad():
            lgb = lp.unsqueeze(0)                               # (1,260)
            nb_emb = emb[torch.tensor([nb if hit else 0], device=DEV)]
            h = torch.tensor([[1.0 if hit else 0.0]], device=DEV)
            g = gate(lgb, nb_emb, h)                            # (1,1)
        mix = (1 - g[0, 0]) * lp
        if hit:
            mix = mix.clone()
            mix[nb] = mix[nb] + g[0, 0]
        nxt = int(torch.argmax(mix))
        stats["steps"] += 1
        if hit:
            stats["hits"] += 1
            stats["sims"].append(sim)
            if nxt == nb:
                stats["followed"] += 1
        if log is not None and step < logn:
            trace.append((step, hit, sim, float(g[0, 0]), int(nb), nxt))
            log.write("  step %d hit=%s sim=%d g=%.3f stored=%r chose=%r %s\n" % (
                step, hit, sim, float(g[0, 0]), chr(nb) if 32 <= nb < 127 else nb,
                chr(nxt) if 32 <= nxt < 127 else nxt,
                "" if nxt != nb else "[copy]"))
            log.flush()
        seq = torch.cat([seq, torch.tensor([nxt], device=seq.device)])
    return seq, stats, trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--train", default=TRAIN)
    ap.add_argument("--probes", default=PROBES)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--cands", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=16)
    ap.add_argument("--table_bits", type=int, default=20)
    ap.add_argument("--len", type=int, default=400)
    ap.add_argument("--out", default="/data/ornith-byte/runs/fa_v2_samples.txt")
    a = ap.parse_args()

    torch.manual_seed(0)
    model, _ck = runcopyfix.load_model(a.ckpt)
    model.eval()
    gate = load_gate(DEV)
    emb = model.emb.weight.detach()

    ix = ByteIndexV2(table_bits=a.table_bits, k=a.k, cands=a.cands,
                     ctx=a.ctx, device=DEV)
    import time
    t0 = time.time()
    nw = prefill_v2(model, ix, a.train)
    print("prefill_v2: %d windows, occupancy %d, %.1fs (model-free)" % (
        nw, ix.occupancy(), time.time() - t0))

    probes = json.load(open(a.probes))
    out = open(a.out, "w")
    for p in probes["newep"]:
        prefix = torch.tensor(list(p["prefix"].encode("latin-1")),
                              dtype=torch.long, device=DEV)
        t0 = time.time()
        seq, st, _ = greedy_sample_v2(model, gate, emb, ix, prefix, a.len,
                                      log=out)
        gen = bytes(seq[prefix.shape[0]:].tolist())
        rate = st["hits"] / max(st["steps"], 1)
        fol = st["followed"] / max(st["hits"], 1)
        msim = sum(st["sims"]) / max(len(st["sims"]), 1)
        hdr = "SAMPLE v2 k=%d %s: hit_rate %.3f followed %.3f mean_sim %.1f (%.0fs)" % (
            a.k, p["name"], rate, fol, msim, time.time() - t0)
        print(hdr)
        out.write(hdr + "\n" + gen.decode("latin-1") + "\n\n")
        out.flush()
    out.close()
    print("V2-DIAG-DONE")


if __name__ == "__main__":
    main()
