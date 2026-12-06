import sys

import torch
import torch.nn.functional as F

HERE = "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/codegen"
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
sys.path.insert(0, HERE)
from runcopyfix import load_model  # noqa: E402
from copyfix import CopyGate  # noqa: E402
from obindex import ByteIndexV2, key_hashes, prefill_v2  # noqa: E402
from slot_editor import slice_lines, APP  # noqa: E402

dev = "cuda"
model, _ = load_model("/data/ornith-byte/runs/codegen_fa_bal.pt")
emb = model.emb.weight.detach()
gk = torch.load("/data/ornith-byte/loom8_copygate.pt", map_location=dev,
                weights_only=False)
gate = CopyGate(d_emb=128).to(dev)
gate.load_state_dict(gk["gate"] if "gate" in gk else gk)
gate.eval()
idx = ByteIndexV2(table_bits=20, k=8, cands=16, ctx=16, device=dev)
prefill_v2(model, idx, "/data/ornith-byte/plain/fa-full", batch=8, reverse=True)

draft = ("# TODO: add GET /api/stats - return storage statistics for a folder "
         "(file count and total size)\n" + slice_lines(APP, 367, 379))
pos = draft.index("/api/files")
prompt = draft[:pos].encode("latin-1") + b'"'
print("prompt tail:", prompt[-40:])
seq = torch.tensor(list(prompt[-976:]), dtype=torch.long, device=dev)[None]
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    lg, _ = model(seq, ids_cpu=seq.cpu(), persistent_index=None)
lp = F.log_softmax(lg[0, -1].float(), dim=-1)
key = key_hashes(seq, idx.k)[0, -1]
ctx = seq[0, -(idx.k + idx.ctx): -idx.k]
nb, hit, sim = idx.retrieve(key[None], ctx[None])
nb, hit = int(nb[0]), float(hit[0])
g = float(gate(lp[None], emb[nb][None], torch.tensor([[hit]], device=dev))[0, 0])
top = torch.topk(torch.softmax(lg, dim=-1), 3)
print("base top3:", [(chr(i), round(p, 3)) for p, i in
                     zip(top.values.tolist(), top.indices.tolist())])
print("retrieved nb:", repr(chr(nb)), "hit:", hit, "sim:", float(sim[0]),
      "gate g:", round(g, 4))
p = torch.softmax(lg[0, -1].float(), dim=-1)
g_eff = min(max(g * hit, 0.0), 0.999)
mixed_p = (1.0 - g_eff) * p
mixed_p[nb] = mixed_p[nb] + g_eff
tm = torch.topk(mixed_p, 3)
print("mixed top3:", [(chr(i), round(pv, 3)) for pv, i in
                      zip(tm.values.tolist(), tm.indices.tolist())])
