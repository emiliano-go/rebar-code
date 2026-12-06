"""Gates for generated new-endpoint samples.

Reads codegen_eval.py --samples JSON lines and scores each generation:
1. parse_ok  - prefix+generation parses as a Python module (ast.parse)
2. attr_ratio - dotted attribute names that exist in the corpus vocabulary
3. call_ratio - called function/method names that exist in the corpus vocab
4. style hits - app-style markers (HTTPException / sanitize_path / dict return)

The vocabulary is every identifier in the fastapi corpus train files (app +
venv framework source), so "known" means the name is grounded in codebase or
venv, not invented.

Run: venv python codegen_gates.py samples.jsonl
"""
import ast
import json
import re
import sys
from pathlib import Path

APP = Path("/home/eclipse/Documents/GitHub/ego-backdoor")
VSP = APP / "venv/lib/python3.12/site-packages"

_ident = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def corpus_vocab():
    vocab = set()
    files = [p for p in APP.rglob("*.py") if "venv/" not in str(p)]
    files += [p for p in (VSP / "fastapi").rglob("*.py")]
    files += [p for p in (VSP / "starlette").rglob("*.py")]
    files += [p for p in (VSP / "pydantic").rglob("*.py")]
    for f in files:
        vocab |= set(_ident.findall(f.read_text(errors="ignore")))
    return vocab


def gates_for(prefix, text):
    src = prefix + text
    parse_ok = True
    try:
        ast.parse(src)
    except SyntaxError:
        parse_ok = False
    # dotted attribute uses: ".attr"
    attrs = re.findall(r"\.\s*([A-Za-z_][A-Za-z0-9_]*)", text)
    # called names: "name(" at statement/call position
    calls = re.findall(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", text)
    vocab = VOCAB
    attr_known = [a for a in attrs if a in vocab]
    call_known = [c for c in calls if c in vocab]
    style = [m for m in ("HTTPException", "sanitize_path", "return {",
                         "await ", "raise ") if m in text]
    return {
        "parse_ok": parse_ok,
        "n_attrs": len(attrs),
        "attr_ratio": round(len(attr_known) / len(attrs), 3) if attrs else None,
        "n_calls": len(calls),
        "call_ratio": round(len(call_known) / len(calls), 3) if calls else None,
        "style_markers": style,
        "unknown_names": sorted(set(attrs + calls)
                                 - set(attr_known) - set(call_known))[:8],
    }


if __name__ == "__main__":
    VOCAB = corpus_vocab()
    for line in open(sys.argv[1]):
        r = json.loads(line)
        if r.get("stage") != "sample":
            continue
        probes = json.load(open(
            "/data/ornith-byte/plain/fa-probes.json"))
        pre = next(p["prefix"] for p in probes["newep"]
                   if p["name"] == r["name"])
        g = gates_for(pre, r["text"])
        print(json.dumps({"stage": "gate", "name": r["name"],
                          "mode": r["mode"], **g}), flush=True)
