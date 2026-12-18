"""Context-rich new-endpoint probes: each prefix ends with ~400B of REAL
app code from ego-backdoor main.py (the code a developer has above the
cursor), then the new endpoint's decorator/signature/docstring.

Rationale (measured 06/12/26): bare prefixes let the base prior (28:1
framework:app by training volume) lead with pydantic internals, and the
drifted 8-grams then match only framework pages. A real file context
anchors both the 128B attention window and the retrieval pre-context.
"""
import json
from pathlib import Path

from research_paths import APP as _APP_ROOT

OUT = Path("/data/ornith-byte/plain")
APP = Path(_APP_ROOT)
main_py = (APP / "main.py").read_text()

# a real endpoint from the app, used verbatim as the "code above the cursor"
anchor = main_py.index('@app.get("/api/files")')
ctx400 = main_py[anchor:anchor + 420]
assert 'sanitize_path' in ctx400, "anchor excerpt must be real app code"

NEW = [
    ("get_stats", '@app.get("/api/stats")\nasync def get_stats(\n    path: str = "",\n):\n    """API endpoint for storage statistics."""\n'),
    ("rename_item", '@app.post("/api/rename")\nasync def rename_item(\n    path: str,\n    new_name: str,\n):\n    """API endpoint to rename a file or folder."""\n'),
    ("search_items", '@app.get("/api/search")\nasync def search_items(\n    query: str,\n):\n    """API endpoint to search files by name."""\n'),
    ("share_item", '@app.post("/api/share")\nasync def share_item(\n    path: str,\n):\n    """API endpoint to create a share link for a file."""\n'),
]

probes = {"newep": []}
for name, sig in NEW:
    probes["newep"].append({
        "name": name,
        "prefix": ctx400 + "\n\n" + sig,
        "target": ""})

(OUT / "fa-probes2.json").write_text(json.dumps(probes, indent=1))
print("wrote %d context-rich probes, anchor excerpt: %r..." % (
    len(probes["newep"]), ctx400[:80]))
