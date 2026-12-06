"""Template-anchored probes: a real endpoint from the app sits in-context
right before the new endpoint's signature, so generation is anchored on the
same tile (the 1024B window covers template + new signature + generation).
Targets stay the reference implementations for CE comparability."""
import json

MAIN = "/home/eclipse/Documents/GitHub/ego-backdoor/main.py"
lines = open(MAIN, encoding="utf-8").read().split("\n")


def slice_lines(a, b):
    return "\n".join(lines[a - 1 : b])


# real templates, verbatim from main.py
T_LIST = slice_lines(367, 379)     # GET /api/files
T_FOLDER = slice_lines(488, 517)   # POST /api/create-folder
T_PREVIEW = slice_lines(380, 397)  # GET /api/preview

TARGETS = json.load(open("/data/ornith-byte/plain/fa-probes.json"))
REF = {p["name"]: p["target"] for p in TARGETS["newep"]}


def mk(name, template, sig):
    return {
        "name": name,
        "prefix": template + "\n\n" + sig,
        "target": REF[name],
    }


probes = {"newep": [
    mk("get_stats", T_LIST,
       '@app.get("/api/stats")\nasync def get_stats(\n    path: str = "",\n):\n    """API endpoint for storage statistics."""\n'),
    mk("rename_item", T_FOLDER,
       '@app.post("/api/rename")\nasync def rename_item(\n    path: str = Form(""),\n    new_name: str = Form(...),\n):\n    """Rename a file or folder."""\n'),
    mk("search_items", T_LIST,
       '@app.get("/api/search")\nasync def search_items(\n    query: str,\n):\n    """API endpoint for searching files."""\n'),
    mk("share_item", T_PREVIEW,
       '@app.get("/api/share")\nasync def share_item(\n    path: str,\n):\n    """Create a share link for a file."""\n'),
]}

open("/data/ornith-byte/plain/fa-probes3.json", "w").write(json.dumps(probes, indent=1))
for p in probes["newep"]:
    print(p["name"], "prefix", len(p["prefix"]), "bytes")
