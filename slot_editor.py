"""Slot editor: retrieval-drafted, model-slotted endpoint generation.

The 06/12 measurements: free generation drifts after ~35 clean bytes; the
template beyond ~192 B back is invisible to attention. So this inverts the
roles - the SYSTEM holds the structure (a real template endpoint copied
verbatim plus a one-line TODO ticket stating the intent) and the model only
writes short replacement spans, each <= 48 B, each anchored by the draft
bytes immediately around it and by the V2 retrieval book (k=8, context-
scored candidates).

Per probe:
  draft = "# TODO: <intent>\n" + <real template endpoint>
  slots = [(old_span, stop)] ordered top-to-bottom; each old_span is CUT from
          the draft and the model generates the replacement (greedy, V2 hits
          gate-mixed into the base logits, stop at newline or 48 B).
  gates = ast.parse of the assembled endpoint + API grounding (attr/call
          names vs codebase+venv vocab) - the same bar as the free-gen round.

Run: venv python slot_editor.py --out /data/ornith-byte/runs/slots.txt
"""
import argparse
import ast
import json
import re
import sys

import torch
import torch.nn.functional as F

HERE = "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/codegen"
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom")
sys.path.insert(0, HERE)
from runcopyfix import load_model  # noqa: E402
from copyfix import CopyGate, mixed_log_probs  # noqa: E402
from obindex import ByteIndexV2, key_hashes, prefill_v2  # noqa: E402

dev = "cuda"
APP = "/home/eclipse/Documents/GitHub/ego-backdoor/main.py"
FA_FULL = "/data/ornith-byte/plain/fa-full"
GATE_CKPT = "/data/ornith-byte/loom8_copygate.pt"


def slice_lines(path, a, b):
    with open(path, encoding="latin-1") as f:
        lines = f.read().splitlines()
    return "\n".join(lines[a - 1: b])


def gen_span(model, gate, emb, idx, prompt, stop=b"\n", maxlen=48, gforce=None):
    """Greedy-generate up to maxlen bytes from prompt; stop at the stop byte
    (which is emitted) or maxlen. V2 retrieval each step, gate-mixed."""
    seq = torch.tensor(list(prompt[-976:]), dtype=torch.long, device=dev)[None]
    out = []
    for _ in range(maxlen):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = model(seq, ids_cpu=seq.cpu(), persistent_index=None)
        lp = F.log_softmax(lg[0, -1].float(), dim=-1)
        key = key_hashes(seq, idx.k)[0, -1]
        ctx = seq[0, -(idx.k + idx.ctx): -idx.k]
        nb, hit, sim = idx.retrieve(key[None], ctx[None])
        nb, hit = int(nb[0]), float(hit[0])
        g = gforce if gforce is not None else float(
            gate(lp[None], emb[nb][None], torch.tensor([[hit]], device=dev))[0, 0])
        # p(t) = (1-g*hit) p_base(t) + g*hit [t == stored]  (prob space;
        # mixed_log_probs is a loss-at-targets helper and cannot be used to
        # build the argmax distribution - its targets=None path drops the
        # stored byte entirely, which silently zeroed retrieval in gen v1.)
        p = torch.softmax(lg[0, -1].float(), dim=-1)
        g_eff = min(max(g * hit, 0.0), 0.999)
        mixed_p = (1.0 - g_eff) * p
        mixed_p[nb] = mixed_p[nb] + g_eff
        nxt = int(mixed_p.argmax())
        out.append(nxt)
        seq = torch.cat([seq, torch.tensor([[nxt]], device=dev)], dim=1)
        if nxt == stop[0] and len(out) > 1:
            break
    return bytes(out)


# slot = (old_span, open_b, stop_b, close_b, [maxlen], [gforce])
#   intent slots (route/name/docstring) run gforce=0.0: the TODO line is in
#   the attention window and the book can only supply the OLD value - the
#   copy mechanism is precisely wrong there. Structure slots (params/body/
#   return) run gforce=0.9: copy the book's real API patterns verbatim.
PROBES = {
    "get_stats": {
        "intent": "add GET /api/stats - return storage statistics for a folder "
                  "(file count and total size)",
        "template": lambda: slice_lines(APP, 367, 379),
        "slots": [
            ("SYS", "/api/files", "route"),
            ("SYS", "list_files", "name"),
            ("SYS", "API endpoint for file listing.", "docstring"),
            ('return {"items": items, "current_path": '
             'str(safe_path.relative_to(BASE_FILES_DIR))}', b"", b"\n", b"", 96, 0.9),
        ],
    },
    "rename_item": {
        "intent": "add POST /api/rename - rename a file or folder given its "
                  "path and a new name",
        "template": lambda: slice_lines(APP, 488, 517),
        "slots": [
            ("SYS", "/api/create-folder", "route"),
            ("SYS", "create_folder", "name"),
            ("SYS", "Create a new folder.", "docstring"),
            ("folder_name: str = Form(...)", b"", b",", b"", 48, 0.9),
            ("new_folder.mkdir()", b"", b"\n", b"", 48, 0.9),
            ('"message": f"Folder \'{folder_name}\' created success",', b"", b"\n", b"", 96, 0.9),
        ],
    },
    "search_items": {
        "intent": "add GET /api/search - find files whose name contains the "
                  "search query",
        "template": lambda: slice_lines(APP, 367, 379),
        "slots": [
            ("SYS", "/api/files", "route"),
            ("SYS", "list_files", "name"),
            ("SYS", "API endpoint for file listing.", "docstring"),
            ('path: str = ""', b"", b",", b"", 48, 0.9),
            ("items = get_directory_listing(safe_path)", b"", b"\n", b"", 96, 0.9),
            ('return {"items": items, "current_path": '
             'str(safe_path.relative_to(BASE_FILES_DIR))}', b"", b"\n", b"", 96, 0.9),
        ],
    },
    "share_item": {
        "intent": "add GET /api/share - create a share link for a file",
        "template": lambda: slice_lines(APP, 380, 397),
        "slots": [
            ("SYS", "/api/preview", "route"),
            ("SYS", "preview_file", "name"),
            ("SYS", "API endpoint for file preview.", "docstring"),
            ("preview = await get_file_preview(safe_path)", b"", b"\n", b"", 96, 0.9),
            ('"preview": preview,', b"", b",", b"", 48, 0.9),
        ],
    },
}


def corpus_vocab():
    import os
    words = set()
    for root, dirs, files in os.walk("/home/eclipse/Documents/GitHub/ego-backdoor"):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "node_modules")]
        for f in files:
            if f.endswith(".py"):
                try:
                    txt = open(os.path.join(root, f), encoding="latin-1").read()
                except OSError:
                    continue
                words |= set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", txt))
    venv = ("/home/eclipse/Documents/GitHub/ego-backdoor/venv/lib/"
            "python3.12/site-packages")
    if os.path.isdir(venv):
        for root, dirs, files in os.walk(venv):
            dirs[:] = [d for d in dirs if d not in ("__pycache__", "tests")]
            for f in files:
                if f.endswith(".py"):
                    try:
                        txt = open(os.path.join(root, f), encoding="latin-1",
                                   errors="ignore").read()
                    except OSError:
                        continue
                    words |= set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", txt))
    return words


def gates(endpoint_text, vocab):
    r = {"parse_ok": True, "attr_ratio": None, "call_ratio": None,
         "new_names": []}
    try:
        tree = ast.parse(endpoint_text)
    except SyntaxError as e:
        r["parse_ok"] = False
        r["parse_err"] = str(e)[:120]
        return r
    attrs, calls = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            attrs.add(node.attr)
        elif isinstance(node, ast.Call):
            f = node.func
            calls.add(getattr(f, "id", None) or getattr(f, "attr", None))
    attrs, calls = {a for a in attrs if a}, {c for c in calls if c}
    r["attr_ratio"] = round(sum(a in vocab for a in attrs) / len(attrs), 3) if attrs else None
    r["call_ratio"] = round(sum(c in vocab for c in calls) / len(calls), 3) if calls else None
    r["new_names"] = sorted((attrs | calls) - vocab)[:8]
    return r


def sys_fill(intent, slot):
    """Deterministic fills from the TODO line - the model measurably cannot
    write intent-bearing content (route/name/docstring): free-writing drifts
    and retrieval can only return the OLD value. The spec is text; parse it."""
    kind = slot[2]
    m = re.search(r"(?:GET|POST|PUT|DELETE)\s+(/\S+?)(?:\s+-\s+|\s*$)", intent)
    route = m.group(1) if m else ""
    if kind == "route":
        return route
    if kind == "name":
        verb = "get" if "GET" in intent else "post"
        stem = route.rsplit("/", 1)[-1].replace("-", "_")
        return verb + "_" + stem
    if kind == "docstring":
        desc = re.sub(r"^.*?(?:GET|POST|PUT|DELETE)\s+\S+\s*-\s*", "", intent).strip()
        return desc[0].upper() + desc[1:].rstrip(".") + "." if desc else "API endpoint."
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/codegen_fa_bal.pt")
    ap.add_argument("--out", default="/data/ornith-byte/runs/slots.txt")
    ap.add_argument("--gforce", type=float, default=None)
    a = ap.parse_args()

    model, _ = load_model(a.ckpt)
    emb = model.emb.weight.detach()
    gk = torch.load(GATE_CKPT, map_location=dev, weights_only=False)
    gate = CopyGate(d_emb=128).to(dev)
    gate.load_state_dict(gk["gate"] if "gate" in gk else gk)
    gate.eval()
    idx = ByteIndexV2(table_bits=20, k=8, cands=16, ctx=16, device=dev)
    n = prefill_v2(model, idx, FA_FULL, batch=8, reverse=True)
    print(json.dumps({"stage": "prefill", "windows": n}), flush=True)
    vocab = corpus_vocab()
    print(json.dumps({"stage": "vocab", "words": len(vocab)}), flush=True)

    report = {}
    with open(a.out, "w") as fh:
        for name, spec in PROBES.items():
            draft = ("# TODO: " + spec["intent"] + "\n" + spec["template"]())
            gen_log = []
            for slot in spec["slots"]:
                if slot[0] == "SYS":
                    # deterministic intent extraction: the route/name/
                    # docstring live verbatim in the TODO line; a regex is
                    # exact where the model measurably cannot read.
                    draft = draft.replace(slot[1], sys_fill(spec["intent"], slot), 1)
                    gen_log.append({"slot": slot[1], "gen": sys_fill(spec["intent"], slot)})
                    continue
                old, open_b, stop_b, close_b = slot[0], slot[1], slot[2], slot[3]
                maxlen = slot[4] if len(slot) > 4 else 48
                gforce = slot[5] if len(slot) > 5 else a.gforce
                if old not in draft:
                    gen_log.append({"slot": old, "missing": True})
                    continue
                pos = draft.index(old)
                prompt = (draft[:pos]).encode("latin-1") + open_b
                got = gen_span(model, gate, emb, idx, prompt, stop=stop_b,
                               maxlen=maxlen, gforce=gforce)
                if stop_b and got.endswith(stop_b):
                    got = got[:-len(stop_b)]
                rep = (open_b + got + close_b).decode("latin-1", "replace")
                draft = draft.replace(old, rep, 1)
                gen_log.append({"slot": old, "gen": rep.strip()})
            g = gates(draft, vocab)
            report[name] = {"gates": g, "gens": gen_log}
            print(json.dumps({"probe": name, "gates": g}), flush=True)
            fh.write(f"===== {name} =====\n{draft}\n\n")
            fh.flush()
    print(json.dumps({"stage": "done", "out": a.out}), flush=True)


if __name__ == "__main__":
    main()
