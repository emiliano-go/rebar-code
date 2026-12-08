"""Regression suite for shapegen: discovery, slots, tickets, the ladder.

No checkpoint and no corpus: everything here is structural, so the suite
runs in a second and can be trusted in CI. The model run is measured
separately (``shapegen.py --model``).

Each check prints one line; the last line is the verdict.
"""
import os
import sys
import tempfile
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import shapegen  # noqa: E402

FIXTURE = '''\
from fastapi import FastAPI

app = FastAPI()


@app.get("/items")
def list_items(path: str = "") -> dict:
    """List items under a path."""
    safe = sanitize(path)
    items = get_listing(safe)
    return {"items": items, "path": path}


def helper(name: str) -> str:
    value = name.strip()
    return value.upper()


def wide(config: dict) -> dict:
    return {"a": config.get("a", 0), "b": config.get("b", 0), "c": config.get("c", 0), "d": config.get("d", 0), "e": config.get("e", 0)}


def multi(rows):
    total = sum(
        row.value for row in rows)
    return total


class Store:
    def load(self, key):
        row = self.cache.get(key)
        return row or {}
'''

BROKEN = "def nope(:\n    pass\n"

PASS, FAIL = [], []


def check(name, got, want):
    ok = got == want
    (PASS if ok else FAIL).append(name)
    print("%-34s %s  got=%r want=%r" % (name, "ok" if ok else "FAIL", got, want))


def main():
    tmp = tempfile.mkdtemp(prefix="shapegen-test-")
    with open(os.path.join(tmp, "app.py"), "w") as fh:
        fh.write(FIXTURE)
    with open(os.path.join(tmp, "broke.py"), "w") as fh:
        fh.write(BROKEN)

    shapes, skipped = shapegen.discover([tmp])
    by_name = {s.name: s for s in shapes}
    check("skips unparsable file", skipped, 1)
    check("finds every definition", sorted(by_name), ["helper", "list_items", "load", "multi", "wide"])
    check("kind: route", by_name["list_items"].kind, "route")
    check("kind: function", by_name["helper"].kind, "function")
    check("kind: method", by_name["load"].kind, "method")
    check("route parsed", by_name["list_items"].route, "GET /items")
    check("docstring kept", by_name["list_items"].docstring, "List items under a path.")

    # Slots: single-line statements only, the docstring is not a statement,
    # the parameters are not statements.
    route_slots = [s.text for s in shapegen.slots_for(by_name["list_items"])]
    check("route slots", route_slots,
          ["safe = sanitize(path)", "items = get_listing(safe)",
           'return {"items": items, "path": path}'])
    check("method slots", [s.text for s in shapegen.slots_for(by_name["load"])],
          ["row = self.cache.get(key)", "return row or {}"])
    check("long statement skipped", shapegen.slots_for(by_name["wide"]), [])
    check("multi-line skipped",
          [s.text for s in shapegen.slots_for(by_name["multi"])], ["return total"])

    # Identity fills must reproduce the source exactly, which is what makes
    # the offsets and the delta bookkeeping trustworthy.
    shape = by_name["list_items"]
    slots = shapegen.slots_for(shape)
    check("identity assemble", shapegen.assemble(
        shape, [(s, s.text) for s in slots]), shape.source)
    check("prefix ends at slot", shapegen.prefix_of(shape, [], slots[1]),
          shape.source[:slots[1].start])

    # Conditioning: the ticket leads, and a one-line definition still clears
    # the retriever's k plus context window.
    cond = shapegen.condition(shape, slots[0], [])
    check("condition leads with the ticket",
          cond.startswith("# TODO: add GET /items"), True)
    short = by_name["helper"]
    short_slot = shapegen.slots_for(short)[0]
    check("short shape conditioning clears the window",
          len(shapegen.condition(short, short_slot, []).encode()) >= 24, True)

    # The ladder: each rung catches a different class of change.
    src = shape.source
    graded = shapegen.grade(src, src)
    check("grade: identical", (graded["parse"], graded["structure"],
                               graded["literal"], graded["exact"]),
          (True, True, True, True))
    spaced = src.replace("sanitize(path)", "sanitize( path )")
    graded = shapegen.grade(src, spaced)
    check("grade: whitespace only", (graded["literal"], graded["exact"]), (True, False))
    renamed = src.replace('"items"', '"rows"')
    graded = shapegen.grade(src, renamed)
    check("grade: literal changed", (graded["structure"], graded["literal"]), (True, False))
    composed = src.replace("items = get_listing(safe)",
                           "items = get_listing(safe) if safe else []")
    graded = shapegen.grade(src, composed)
    check("grade: composition refused", graded["structure"], False)
    graded = shapegen.grade(src, "def broken(:\n")
    check("grade: unparsable", graded["parse"], False)

    # Tickets: synthesized from the shape, parsed back deterministically.
    ticket = shapegen.ticket_for(shape)
    check("ticket text", ticket, "# TODO: add GET /items - List items under a path.")
    parsed = shapegen.parse_ticket(ticket)
    check("ticket route", parsed["route"], "/items")
    check("ticket verb", parsed["verb"], "GET")
    check("ticket doc", parsed["doc"], "List items under a path.")
    check("ticket name is a convention", parsed["name"], "get_items")
    check("ticket name is not invented", parsed["name"] == shape.name, False)
    check("fill route", shapegen.fill_ticket(ticket, "route"), "/items")
    check("fill name", shapegen.fill_ticket(ticket, "name"), "get_items")
    check("fill doc", shapegen.fill_ticket(ticket, "doc"),
          "List items under a path.")

    # Coverage mode: the whole pipeline without a model.
    rows, stats = shapegen.coverage(shapes, {"route", "method", "function"})
    check("coverage shapes", stats["shapes"], 5)
    check("coverage kinds", (stats["route"], stats["method"], stats["function"]),
          (1, 1, 3))
    check("coverage slots", stats["slots"], 8)
    check("coverage name matches real name", stats["name_match"], 0)
    check("coverage rows carry the ticket",
          all(r["ticket"].startswith("# TODO:") for r in rows), True)

    total = len(PASS) + len(FAIL)
    print("SHAPEGEN-DONE %d/%d" % (len(PASS), total))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
