"""Architecture drift guard: the branch still matches the base.

rebar-code copies exactly one core file from the standard branch
(rebarloop_fast.py) and reaches every other core module through core.py.
This test makes both relationships executable:

  1. from the ``dev = "cuda"`` marker onward, the branch copy and the
     base file must be byte-identical - a loop change in the base shows
     up here the moment the pin moves, and the seam import block is the
     only permitted difference;
  2. every name core.py re-exports must resolve, so the seam cannot
     claim an export the base no longer provides;
  3. the checkout, the gitlink and ``model/BASE_PIN`` all name the same
     commit, so a pin move that forgot one of the three fails here.

The base is whatever ``core.REBAR`` resolved: the pinned ``vendor/rebar``
submodule when one is checked out, the sibling checkout otherwise. Both
base layouts are searched (``model/`` and the flat root), and a base that
ships no decoder is a failure rather than a silent skip.

Run: python test_sync.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, HERE)
import core  # noqa: E402
import rebar_paths  # noqa: E402

# The checkout the branch actually runs on, not an assumed directory.
REBAR = core.REBAR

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
    print("BASE %s (%s)" % (REBAR, core.REBAR_SOURCE))
    pin = rebar_paths.BASE_PIN
    gate("BASE_PIN is a full 40-hex sha",
         len(pin) == 40 and all(c in "0123456789abcdef" for c in pin), pin)
    gate("the resolved checkout is at BASE_PIN",
         rebar_paths.head(REBAR) == pin, rebar_paths.head(REBAR))
    gate("the gitlink is mode 160000 at BASE_PIN",
         rebar_paths.gitlink_sha() == pin, rebar_paths.gitlink_sha())
    gate("the resolver reports the pin on the winner",
         core.REBAR_PIN.get("expected") == pin, core.REBAR_PIN)
    copy = os.path.join(HERE, "rebarloop_fast.py")
    base = next((p for p in (os.path.join(REBAR, "rebarloop_fast.py"),
                             os.path.join(REBAR, "model",
                                          "rebarloop_fast.py"))
                 if os.path.exists(p)), None)
    if base is None:
        gate("the base ships the decoder the copy came from", False,
             "no rebarloop_fast.py in %s or its model/" % REBAR)
        print("SYNC-DONE %d/%d" % (len(core.__all__) + 6 - len(FAILS),
                                   len(core.__all__) + 6))
        return 1

    b, c = body_from(base), body_from(copy)
    gate("decoder copy body matches the base",
         b is not None and c is not None and b == c,
         "%s vs %s lines" % (len(b or []), len(c or [])))
    with open(copy, encoding="utf-8") as fh:
        gate("decoder copy imports through the seam",
             "from core import" in fh.read())

    missing = [n for n in core.__all__ if not hasattr(core, n)]
    gate("every seam export resolves", not missing, ",".join(missing))

    total = len(core.__all__) + 6
    print("SYNC-DONE %d/%d" % (total - len(FAILS), total))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
