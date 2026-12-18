"""FastAPI round corpus: the app's own code plus its venv framework source.

"Based not only in code but also in venv": the training stream is the
ego-backdoor app (7 files) concatenated with the framework source it runs on
(fastapi, starlette, pydantic, pydantic_core from its own venv), so the model
sees both the app's endpoint style and the APIs those endpoints call into.

Held-out val: 2 app files (create_user.py, database.py) + every 10th sorted
framework file. Probes: real windows from train/val files PLUS "newep" probes -
four endpoints that do not exist anywhere in the app (stats, rename, search,
share), each with the app's exact decorator/docstring style as prefix and a
plausible in-style reference body as CE target.

Run: venv python codegen_corpus2.py
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "model"))
from core import PlainWriter  # noqa: E402
from training_paths import APP as _APP_ROOT  # noqa: E402

APP = Path(_APP_ROOT)
VSP = APP / "venv/lib/python3.12/site-packages"
OUT = Path("/data/ornith-byte/plain")
TRAIN = OUT / "fa-train"
VAL = OUT / "fa-val"

# ---- app split -----------------------------------------------------------
app_files = sorted(str(p) for p in APP.rglob("*.py")
                    if "venv/" not in str(p) and "site-packages" not in str(p))
app_val = [p for p in app_files
           if p.endswith(("create_user.py", "database.py"))]
app_train = [p for p in app_files if p not in app_val]

# ---- venv framework split -------------------------------------------------
fw_files = []
for pkg in ("fastapi", "starlette", "pydantic", "pydantic_core"):
    fw_files += sorted(str(p) for p in (VSP / pkg).rglob("*.py"))
fw_val = [p for i, p in enumerate(fw_files) if i % 10 == 0]
fw_train = [p for i, p in enumerate(fw_files) if i % 10 != 0]


def write_shards(dirname, files):
    d = Path(dirname)
    d.mkdir(parents=True, exist_ok=True)
    w = PlainWriter(d)
    n = 0
    for f in files:
        w.add_doc(Path(f).read_bytes())
        n += 1
    meta = w.close()
    return n, meta


def head_tail(path, head_b=240, tail_b=420):
    b = Path(path).read_bytes()
    lines = b.split(b"\n")
    cut = 0
    total = 0
    for i, ln in enumerate(lines):
        total += len(ln) + 1
        if total >= head_b:
            cut = i + 1
            break
    prefix = b"\n".join(lines[:cut])
    rest = b"\n".join(lines[cut:])
    return prefix.decode("latin-1"), rest[:tail_b].decode("latin-1")


# new endpoints absent from the app; prefix = the app's decorator + signature
# style, target = a plausible in-style reference body (CE target only)
NEW_EPS = [
    ("get_stats", '@app.get("/api/stats")\nasync def get_stats(\n    path: str = "",\n):\n    """API endpoint for storage statistics."""',
     """
    safe_path = sanitize_path(path)
    
    if not safe_path.exists() or not safe_path.is_dir():
        raise HTTPException(status_code=404, detail="Directory not found")
    
    total_files, total_size = get_directory_stats(safe_path)
    return {"total_files": total_files, "total_size": total_size}"""),
    ("rename_item", '@app.post("/api/rename")\nasync def rename_item(\n    path: str = Form(""),\n    new_name: str = Form(...),\n):\n    """Rename a file or folder."""',
     """
    safe_path = sanitize_path(path)
    
    if not safe_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    
    target_path = safe_path.parent / new_name
    if target_path.exists():
        raise HTTPException(status_code=400, detail="Target already exists")
    
    safe_path.rename(target_path)
    return {"success": True}"""),
    ("search_items", '@app.get("/api/search")\nasync def search_items(\n    query: str,\n    path: str = "",\n):\n    """API endpoint for file search."""',
     """
    safe_path = sanitize_path(path)
    
    if not safe_path.exists() or not safe_path.is_dir():
        raise HTTPException(status_code=404, detail="Directory not found")
    
    results = []
    for item in safe_path.rglob(query):
        results.append(str(item.relative_to(BASE_FILES_DIR)))
    return {"results": results}"""),
    ("share_item", '@app.post("/api/share")\nasync def share_item(\n    path: str = Form(""),\n    hours: int = Form(24),\n):\n    """Create a share link for a file."""',
     """
    safe_path = sanitize_path(path)
    
    if not safe_path.exists() or safe_path.is_dir():
        raise HTTPException(status_code=404, detail="File not found")
    
    token = str(uuid.uuid4())
    expires = datetime.now() + timedelta(hours=hours)
    
    db = SessionLocal()
    db.add(SharedFile(token=token, path=str(safe_path), expires_at=expires))
    db.commit()
    
    return {"share_url": f"/share/{token}"}"""),
]


def main():
    n_tr, meta_tr = write_shards(TRAIN, app_train + fw_train)
    n_va, meta_va = write_shards(VAL, app_val + fw_val)
    n_fu, meta_fu = write_shards(OUT / "fa-full", app_files + fw_files)
    print(json.dumps({"stage": "shards", "train_files": n_tr,
                      "train_positions": meta_tr.get("positions"),
                      "val_files": n_va,
                      "val_positions": meta_va.get("positions"),
                      "full_files": n_fu,
                      "full_positions": meta_fu.get("positions"),
                      "app_train": app_train, "app_val": app_val}))

    probes = {"train": [], "val": [], "newep": []}
    for f in app_train[:2] + app_val[:2]:
        pre, tgt = head_tail(f)
        tag = "val" if f in app_val else "train"
        probes[tag].append({"name": Path(f).name, "prefix": pre, "target": tgt})
    for name, pre, tgt in NEW_EPS:
        probes["newep"].append({"name": name, "prefix": pre, "target": tgt})
    (OUT / "fa-probes.json").write_text(json.dumps(probes, indent=1))
    print(json.dumps({"stage": "probes",
                      "train": [p["name"] for p in probes["train"]],
                      "val": [p["name"] for p in probes["val"]],
                      "newep": [p["name"] for p in probes["newep"]]}))


if __name__ == "__main__":
    main()
