"""Architecture drift guard: the branch still matches the base.

rebar-code copies exactly one core file from the standard branch
(rebarloop_fast.py) and reaches every other core module through core.py.
This test makes both relationships executable:

  1. from the ``dev = "cuda"`` marker onward, the branch copy and the
     base file must be byte-identical - a loop change in ../rebar shows
     up here the moment it lands, and the seam import block is the only
     permitted difference;
  2. every name core.py re-exports must resolve, so the seam cannot
     claim an export the base no longer provides.

The base is resolved relative to this repo, so the test works on any
checkout where the two repos sit side by side, and skips cleanly when
it does not.

Run: python test_sync.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REBAR = os.path.join(HERE, os.pardir, "rebar")

sys.path.insert(0, HERE)
import core  # noqa: E402

FAILS = []


def gate(name, ok, detail=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, detail))
    if not ok:
        FAILS.append(name)


def body_from(path, marker='dev = "cuda"'):
    """Everything from the line starting with marker onward (None if absent)."""
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    for i, line in enumerate(lines):
        if line.startswith(marker):
            return lines[i:]
    return None


def main():
    base = os.path.join(REBAR, "rebarloop_fast.py")
    copy = os.path.join(HERE, "rebarloop_fast.py")
    if not os.path.exists(base):
        print("SKIP the base is not next to this repo: %s" % base)
        print("SYNC-DONE 0/0")
        return 0

    b, c = body_from(base), body_from(copy)
    gate("decoder copy body matches the base",
         b is not None and c is not None and b == c,
         "%s vs %s lines" % (len(b or []), len(c or [])))
    with open(copy, encoding="utf-8") as fh:
        gate("decoder copy imports through the seam",
             "from core import" in fh.read())

    missing = [n for n in core.__all__ if not hasattr(core, n)]
    gate("every seam export resolves", not missing, ",".join(missing))

    total = len(core.__all__) + 2
    print("SYNC-DONE %d/%d" % (total - len(FAILS), total))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
