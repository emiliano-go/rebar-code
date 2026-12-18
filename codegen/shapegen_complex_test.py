"""Regression suite for the complex slot mode, repair and the step loop.

No checkpoint and no corpus: every check is structural, so it runs in a
second. The recorded baseline behaviour is covered by ``shapegen_test.py``;
this suite covers only what was added, plus the negatives that keep the
ladder honest (identity is never a solve, invalid code is refused, a repair
that only puts the original back is labelled unchanged).

Each check prints one line; the last line is the verdict.
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import shapegen  # noqa: E402

FIXTURE = '''\
placeholder = 0


class Store:
    """A store."""

    limit = 10

    def load(self, key: str, default: dict | None = None) -> dict:
        """Load a row.

        Falls back to the default.
        """
        row = self.cache.get(key)
        if row is None:
            row = dict(default or {})
        return row

    async def fetch(self, key, *args, **kwargs):
        value = await self.load(key)
        return value


@decorator("x")
def outer(items: list[int]) -> int:
    total = sum(items)
    result = (
        total
        + len(items))
    def inner(n: int) -> int:
        return n + total
    return inner(result) + inner(total)
'''

PASS, FAIL = [], []


def check(name, got, want):
    ok = got == want
    (PASS if ok else FAIL).append(name)
    print("%-42s %s  got=%r want=%r" % (name, "ok" if ok else "FAIL", got, want))


def gen_retry(_shape, slot, _fills, attempt):
    """First attempt breaks parse, second is the truth: the stand-in for an
    AST-feedback retry without a model."""
    if attempt == 0:
        return ""
    return slot.text if attempt == 1 else None


def gen_broken(_shape, slot, _fills, attempt):
    """First attempt is unparsable, second is the truth."""
    if attempt == 0:
        return "def ("
    return slot.text if attempt == 1 else None


def gen_invalid(_shape, _slot, _fills, attempt):
    return "def (" if attempt == 0 else None


def main():
    tmp = tempfile.mkdtemp(prefix="shapegen-complex-")
    path = os.path.join(tmp, "app.py")
    with open(path, "w") as fh:
        fh.write(FIXTURE)

    shapes, skipped = shapegen.discover([tmp], include_classes=True)
    by_name = {s.name: s for s in shapes}
    check("skips nothing", skipped, 0)
    check("class is a shape", by_name["Store"].kind, "class")
    check("async labelled", by_name["fetch"].async_, True)
    check("sync not labelled async", by_name["load"].async_, False)
    check("decorators kept", by_name["outer"].decorators, ["decorator('x')"])
    check("return annotation kept", by_name["outer"].returns, "int")
    check("method knows its class", by_name["load"].class_name, "Store")
    check("nested function is not a method", by_name["inner"].kind, "function")
    check("nested function depth", by_name["inner"].depth, 1)
    check("qualname is the real nesting",
          by_name["load"].qualname, "app.py.Store.load")

    # Legacy slots are unchanged: only single-line direct body statements.
    legacy = [s.text for s in shapegen.slots_for(by_name["load"])]
    check("legacy slots are body lines only", legacy,
          ["row = self.cache.get(key)", "return row"])

    # Complex slots add multi-line, nested and signature spans.
    complex_slots = shapegen.slots_for(by_name["load"], mode="complex")
    scopes = sorted({s.scope for s in complex_slots})
    texts = [s.text for s in complex_slots]
    check("complex scopes", scopes, ["body", "nested", "signature"])
    check("nested statement is a slot", "row = dict(default or {})" in texts,
          True)
    check("signature annotation is a slot", "dict | None" in texts, True)
    check("return annotation is a slot", "dict" in texts, True)
    check("slots stay in source order",
          [s.start for s in complex_slots] == sorted(s.start
                                                     for s in complex_slots),
          True)
    check("slots do not overlap", all(
        a.end <= b.start for a, b in zip(complex_slots, complex_slots[1:])),
        True)

    multi = shapegen.slots_for(by_name["outer"], mode="complex")
    multi_texts = [s.text for s in multi]
    check("multi-line statement is one slot",
          any("\n" in t and t.startswith("result = (") for t in multi_texts),
          True)

    # A class shape's slots are its class-level statements, never its methods.
    class_slots = shapegen.slots_for(by_name["Store"], mode="complex")
    check("class body slot", [s.text for s in class_slots], ["limit = 10"])
    check("class slots are labelled", [s.scope for s in class_slots],
          ["class"])

    # Identity assembly must reproduce the source exactly, for every scope.
    for shape in (by_name["load"], by_name["outer"], by_name["Store"]):
        slots = shapegen.slots_for(shape, mode="complex")
        check("identity assemble %s" % shape.name,
              shapegen.assemble(shape, [(s, s.text) for s in slots]),
              shape.source)

    # The unindented-docstring shape used to crash the whole run.
    graded = shapegen.grade(by_name["load"].source, by_name["load"].source)
    check("unindented docstring parses", graded["parse"], True)
    check("unindented docstring is exact", graded["exact"], True)

    # Repair: bad fills are recovered by reverting, and labelled.
    slots = shapegen.slots_for(by_name["outer"], mode="complex")[:4]
    bad = [(s, "") for s in slots]
    graded = shapegen.grade(by_name["outer"].source,
                            shapegen.assemble(by_name["outer"], bad))
    check("empty fills break structure", graded["structure"], False)
    fills, repaired, log = shapegen.repair(by_name["outer"], bad, graded,
                                          budget=16)
    check("repair recovers parse", repaired["parse"], True)
    check("repair reaches structure", repaired["structure"], True)
    check("repair is labelled unchanged",
          log["repaired_unchanged"], True)
    check("repair tried at most the budget", log["tries"] <= 16, True)

    _f, id_graded, id_log = shapegen.fill_shape(
        by_name["outer"], lambda *a: a[1].text, slots=slots,
        repair_budget=16, verify_steps=True)
    check("identity is structure", id_graded["structure"], True)
    check("identity is never solved", id_log["solved"], False)
    check("identity needs no repair", id_log["repair"]["tries"], 0)

    _f, inv_graded, inv_log = shapegen.fill_shape(
        by_name["outer"], gen_invalid, slots=slots, repair_budget=0,
        max_attempts=1)
    check("invalid-only is refused", inv_graded["parse"], False)
    check("invalid-only is not solved", inv_log["solved"], False)

    # The step loop: verify each fill, retry with a second attempt, revert.
    _f, step_graded, step_log = shapegen.fill_shape(
        by_name["outer"], gen_retry, slots=slots, max_attempts=2,
        verify_steps=True)
    check("retry recovers at the step gate", step_graded["structure"], True)
    check("retry refused the deletion",
          any(s.get("empty") for s in step_log["steps"]), True)
    check("retry used a second attempt",
          any(s["attempt"] == 1 and s["parse"] for s in step_log["steps"]),
          True)
    _f, broken_graded, broken_log = shapegen.fill_shape(
        by_name["outer"], gen_broken, slots=slots, max_attempts=2,
        verify_steps=True)
    check("syntax retry recovers", broken_graded["structure"], True)
    check("syntax retry saw a parse failure",
          any(not s["parse"] for s in broken_log["steps"]), True)
    check("retry reverted nothing", step_log["reverted"], [])

    _f, one_graded, one_log = shapegen.fill_shape(
        by_name["outer"], gen_retry, slots=slots, max_attempts=1,
        verify_steps=True)
    check("one attempt cannot recover", one_log["reverted"],
          [s.start for s in slots])
    check("one attempt leaves the shape valid", one_graded["structure"], True)

    _f, budget_graded, budget_log = shapegen.fill_shape(
        by_name["outer"], gen_retry, slots=slots, max_attempts=2,
        verify_steps=True, step_budget=1)
    check("step budget is honoured", budget_log["budget_exhausted"], True)
    check("step budget still leaves a valid shape",
          budget_graded["structure"], True)

    total = len(PASS) + len(FAIL)
    print("SHAPEGEN-COMPLEX-DONE %d/%d" % (len(PASS), total))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
