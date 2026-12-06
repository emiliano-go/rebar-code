import sys
import torch

HERE = "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/codegen"
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
sys.path.insert(0, HERE)
from runcopyfix import load_model  # noqa: E402
from obindex import ByteIndexV2, key_hashes, prefill_v2  # noqa: E402

dev = "cuda"
model, _ = load_model("/data/ornith-byte/runs/codegen_fa_bal.pt")
idx = ByteIndexV2(table_bits=20, k=8, cands=8, ctx=16, device=dev)
n = prefill_v2(model, idx, "/data/ornith-byte/plain/fa-full", batch=8)
print("prefill windows:", n, "occupancy(all cols):",
      int((idx.fp >= 0).sum()))

for probe in [b'@app.get("', b'    safe_path = sanitize_path(', b"HTTPException(status_code=404"]:
    pad = b"# the app route decorator template below\n" * 2
    seq = torch.tensor(list(pad + probe), dtype=torch.long, device=dev)[None]
    key = key_hashes(seq, idx.k)[0, -1]
    ctx = seq[0, -(idx.k + idx.ctx): -idx.k]
    nb, hit, sim = idx.retrieve(key[None], ctx[None])
    print(repr(probe[-12:]), "hit:", float(hit[0]), "nb:", int(nb[0]),
          "char:", chr(int(nb[0])) if int(nb[0]) < 256 else "?", "sim:", float(sim[0]))
    # cross-check the raw slot
    slot = int(key[0] % idx.size)
    print("  slot:", slot, "fps>=0:", int((idx.fp[slot] >= 0).sum()),
          "fp match:", bool((idx.fp[slot] == key[0]).any()))
