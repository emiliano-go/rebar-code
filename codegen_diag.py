"""Instrumented greedy generation: watch hits, gate, and copy decisions byte by byte."""
import json
import sys

sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/codegen")
import torch
import torch.nn.functional as F

from codegen_eval import (forward_logits, retrieve_hits, prefill, load_model, dev)
from textshards import PlainDataset
from copyfix import ByteIndex, CopyGate

CKPT = sys.argv[sys.argv.index("--ckpt") + 1] if "--ckpt" in sys.argv \
    else "/data/ornith-byte/runs/codegen_sft.pt"
GATE = "/data/ornith-byte/loom8_copygate.pt"
FULL = sys.argv[sys.argv.index("--train") + 1] if "--train" in sys.argv \
    else "/data/ornith-byte/plain/fa-full"
GFORCE = float(sys.argv[sys.argv.index("--gforce") + 1]) \
    if "--gforce" in sys.argv else None
PROBES = json.load(open("/data/ornith-byte/plain/fa-probes.json"))

model, _ck = load_model(CKPT)
model.eval()
emb = model.emb.weight.detach()
gate = CopyGate(d_emb=128).to(dev)
gate.load_state_dict(torch.load(GATE, map_location=dev,
                                weights_only=False)["gate"])
gate.eval()

bidx = ByteIndex(table_bits=21, device=dev)
prefill(model, bidx, FULL, batch=8)

p = PROBES["newep"][0]
ctx = [257] + list(p["prefix"].encode())
out = []
log = []
for i in range(400):
    seq = torch.tensor(ctx[-1024:], dtype=torch.long, device=dev)[None]
    logits = forward_logits(model, seq)
    h, nb = retrieve_hits(model, seq, bidx)
    lg = logits[:, -1].reshape(1, 260)
    hh = h[:, -1].reshape(1, 1)
    nn_ = nb[:, -1]
    base_lp = F.log_softmax(lg, dim=-1)
    g = gate(base_lp, emb[nn_.clamp(0, 259)], hh)
    if GFORCE is not None:
        g = torch.clamp(g, min=GFORCE)
    p_mix = (1 - g * hh) * base_lp.exp()
    if hh.item() > 0:
        p_mix[0, nn_.clamp(0, 259)] += float(g * hh)
    b = int(p_mix.argmax(1).item())
    if b >= 256:
        break
    ctx.append(b)
    out.append(b)
    log.append({"i": i, "hit": int(hh.item() > 0), "g": round(float(g), 3),
                "stored": int(nn_.item()), "chose": b,
                "top": int(base_lp.argmax(1).item())})

txt = bytes(out).decode("latin-1")
hits = sum(r["hit"] for r in log)
copied = sum(1 for r in log if r["hit"] and r["chose"] == r["stored"])
followed = sum(1 for r in log if r["chose"] == r["top"])
print(json.dumps({"hit_rate": round(hits / len(log), 3),
                  "copy_when_hit": round(copied / max(hits, 1), 3),
                  "followed_base": round(followed / len(log), 3),
                  "gate_at_hits": round(sum(r["g"] for r in log if r["hit"]) /
                                        max(hits, 1), 3)}))
print("---- generated ----")
print(txt)
print("---- first 40 steps (i hit g stored chose top) ----")
for r in log[:40]:
    print(r["i"], r["hit"], r["g"], r["stored"], r["chose"], r["top"])
