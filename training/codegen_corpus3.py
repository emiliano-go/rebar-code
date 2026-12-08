"""fa-balanced corpus: app files oversampled x5 and interleaved with the
framework files, so the app's endpoint style gets ~50% of the training
signal instead of 1/28 by volume (measured imbalance, 06/12/26)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "model"))
from core import PlainWriter

APP = Path("/home/eclipse/Documents/GitHub/ego-backdoor")
VSP = APP / "venv/lib/python3.12/site-packages"
OUT = Path("/data/ornith-byte/plain")

train = OUT / "fa-bal-train"
val = OUT / "fa-bal-val"
for d in (train, val):
    for f in d.glob("*"):
        f.unlink()
    d.mkdir(exist_ok=True)

app_files = sorted(str(p) for p in APP.rglob("*.py") if "venv/" not in str(p))
fw_files = []
for pkg in ("fastapi", "starlette", "pydantic", "pydantic_core"):
    fw_files += sorted(str(p) for p in (VSP / pkg).rglob("*.py"))

w_tr = PlainWriter(str(train))
w_va = PlainWriter(str(val))

# val stays honest: the two held-out app files + every 10th framework file
app_val = [p for p in app_files if p.endswith(("create_user.py", "database.py"))]
app_train = [p for p in app_files if p not in app_val]
fw_val = [f for i, f in enumerate(fw_files) if i % 10 == 0]
fw_train = [f for i, f in enumerate(fw_files) if i % 10 != 0]

n = 0
for i in range(5):                       # app x5, interleaved
    for p in app_train:
        w_tr.add_doc(Path(p).read_bytes())
        n += 1
    if i == 0:
        for f in fw_train:
            w_tr.add_doc(Path(f).read_bytes())
            n += 1
for p in app_val + fw_val:
    w_va.add_doc(Path(p).read_bytes())

m_tr = w_tr.close()
m_va = w_va.close()
print("balanced corpus: %d train docs (app x5 + fw), val docs %d" % (
    n, len(app_val) + len(fw_val)))
