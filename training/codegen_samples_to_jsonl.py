"""Convert diag2 sample sections to the gates jsonl format."""
import json
import re
import sys

src, dst = sys.argv[1], sys.argv[2]
out = []
cur = None
for ln in open(src):
    m = re.match(r"SAMPLE v2 k=\d+ (\S+): ", ln)
    if m:
        cur = {"stage": "sample", "name": m.group(1), "mode": "v2", "text": ""}
        continue
    if cur is not None:
        cur["text"] += ln
        if ln.strip() == "" and cur["text"].count("\n") > 3:
            out.append(cur)
            cur = None
if cur is not None:
    out.append(cur)
# trim the step-trace lines the diag writes for the first sample
for r in out:
    r["text"] = "\n".join(l for l in r["text"].split("\n")
                           if not l.startswith("  step "))
with open(dst, "w") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
print("wrote %d samples" % len(out))
