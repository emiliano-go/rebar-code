"""Codebase-conditioned codegen corpus: the harness Python checkout.

The question this corpus serves is NOT "is code learnable" (that is §88's
code-vs-prose pair, code-train/code-val) but "given ONE codebase, can the
model produce code for that codebase". So the split is by FILE inside one
real project: files the model may see (train) and files it may not (val),
deterministic by sorted path, and the val files come from the same project
so style/vocabulary transfer is the only thing being measured.

Probes record exact byte prefixes for later completion tests:
  - train probes: a distinctive function head the model HAS seen -> tests
    copy/memorization ("autocomplete the codebase")
  - val probes: the same shape from held-out files -> tests generalization
    ("write new code for this codebase")

Run: python codegen_corpus.py
"""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "model"))
from core import PlainWriter  # noqa: E402
from training_paths import HARNESS  # noqa: E402

SRC = Path(HARNESS)
OUT = Path("/data/ornith-byte/plain")
TRAIN = OUT / "harness-train"
VAL = OUT / "harness-val"
HOLD_EVERY = 11          # sorted-path index % 11 -> held out
PROBE_PREFIX = 240       # bytes of context given to a completion probe


def collect():
    files = sorted(p for p in SRC.rglob("*.py")
                   if not ({".git", "node_modules", ".venv", "site-packages"}
                           & set(p.parts)))
    train = [p for i, p in enumerate(files) if i % HOLD_EVERY != 0]
    val = [p for i, p in enumerate(files) if i % HOLD_EVERY == 0]
    return train, val


def write_split(paths, root):
    w = PlainWriter(root)
    manifest = []
    for p in paths:
        b = p.read_bytes()
        w.add_doc(b)
        manifest.append({"file": str(p.relative_to(SRC)), "bytes": len(b),
                         "sha256": hashlib.sha256(b).hexdigest()[:16]})
    meta = w.close()
    meta["files"] = manifest
    (root / "corpus_files.json").write_text(json.dumps(meta, indent=1))
    return meta


def make_probe(text, name):
    """First def-line plus PROBE_PREFIX bytes of its body: the model must
    continue the implementation, not the signature (that is given)."""
    import re
    m = re.search(r"^def \w+\([^\n]*\)(?: -> [^\n]*)?:\n", text, re.M)
    if not m:
        return None
    start = m.end()
    body = text[start:start + 800]
    lines = body.split("\n")
    # take whole lines until >= PROBE_PREFIX bytes, cap at the function end
    out, n = [], 0
    for ln in lines:
        if ln and not ln[:1].isspace() and ln.strip():
            break
        out.append(ln)
        n += len(ln) + 1
        if n >= PROBE_PREFIX:
            break
    if n < 80:
        return None
    prefix = m.group(0) + "\n".join(out)
    target_start = start + len("\n".join(out)) + 1
    target = text[target_start:target_start + 400]
    return {"name": name, "prefix": prefix, "target": target[:400]}


def main():
    train, val = collect()
    print("files: %d train, %d held out" % (len(train), len(val)))
    tr = write_split(train, TRAIN)
    va = write_split(val, VAL)
    print("train positions %d, val positions %d"
          % (tr["n_positions"], va["n_positions"]))

    # probes: 3 from train files (memorization), 3 from val (generalization)
    probes = {"train": [], "val": []}
    for tag, paths in (("train", train), ("val", val)):
        for p in paths:
            if len(probes[tag]) >= 3:
                break
            pr = make_probe(p.read_text(errors="replace"),
                            str(p.relative_to(SRC)))
            if pr and len(pr["target"]) >= 200:
                probes[tag].append(pr)
    (OUT / "harness-probes.json").write_text(json.dumps(probes, indent=1))
    print("probes: %d train, %d val" % (len(probes["train"]), len(probes["val"])))
    print("val files:", [f["file"] for f in va["files"]])


if __name__ == "__main__":
    main()
