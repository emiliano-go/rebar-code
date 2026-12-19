#!/usr/bin/env python3
"""Self-checks for the evaluation suite: the parts that can be wrong.

The suite's own instrument is tested before its numbers are trusted: the
Wilson interval, the micro aggregation, the AST oracle, the fixture integrity
(every edit must name text that exists), the canary guard and determinism.

No GPU, no checkpoint, no network: this is the fast check that a change to
eval_suite.py did not silently break the measurement.

Run: python3 codegen/eval_suite_test.py
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import eval_suite  # noqa: E402

FAIL = 0
TOTAL = 0


def gate(name, cond, detail=""):
    global FAIL, TOTAL
    TOTAL += 1
    print("%-60s %s %s" % (name, "PASS" if cond else "FAIL",
                          str(detail)[:200] if not cond else ""), flush=True)
    if not cond:
        FAIL += 1


def main():
    # 1. the interval
    gate("wilson(0,0) is empty",
         eval_suite.wilson(0, 0) == (0.0, 0.0, 0.0))
    p, lo, hi = eval_suite.wilson(5, 10)
    gate("wilson(5,10) brackets 0.5",
         p == 0.5 and lo < 0.5 < hi and lo > 0.2 and hi < 0.8, (p, lo, hi))
    _p, _lo, hi = eval_suite.wilson(10, 10)
    gate("wilson(10,10) upper bound is 1", hi == 1.0, hi)

    # 2. aggregation counts cases, not just outcomes, and excludes na
    outcomes = [
        eval_suite.Outcome("a", "cat", "pass", "", 0, {"k": 2, "n": 2}),
        eval_suite.Outcome("b", "cat", "fail", "", 0, {"k": 0, "n": 1}),
        eval_suite.Outcome("c", "cat", "na", "no component", 0, {}),
    ]
    table = eval_suite.aggregate(outcomes)["cat"]
    gate("aggregate is micro over measured cases",
         (table["k"], table["n"], table["na"], table["cases"])
         == (2, 3, 1, 2), table)
    gate("aggregate carries a Wilson interval",
         table["ci95"][0] <= table["rate"] <= table["ci95"][1], table)

    # 3. the AST oracle
    source = (
        "class A:\n"
        "    @property\n"
        "    def m(self, x: int = 1, *a, **k) -> int:\n"
        "        return x\n"
        "\n"
        "def g():\n"
        "    pass\n"
        "\n"
        "async def h():\n"
        "    pass\n")
    facts = {f.qualname: f for f in eval_suite._ast_defs(source)}
    gate("oracle sees class, method and functions",
         set(facts) == {"A", "A.m", "g", "h"}, sorted(facts))
    method = facts["A.m"]
    gate("oracle params include vararg and kwarg",
         method.params == ("self", "x", "a", "k"), method.params)
    gate("oracle keeps annotations and defaults",
         ("x", "int", "1") in method.param_specs
         and method.returns == "int", method.param_specs)
    gate("oracle reads the decorator as written",
         method.decorators == ("property",), method.decorators)
    gate("oracle sees async", facts["h"].is_async and not facts["g"].is_async)

    # 4. call edges
    edges = eval_suite._call_edges(
        "def a():\n    return b()\n\ndef b():\n    return 1\n")
    gate("call edges point callee -> caller", edges.get("b") == {"a"}, edges)

    # 5. snapshots are byte exact
    root = tempfile.mkdtemp(prefix="eval-suite-test-")
    with open(os.path.join(root, "x.py"), "w") as fh:
        fh.write("x = 1\n")
    snap = eval_suite._snapshot(root)
    gate("snapshot reads a file as bytes",
         snap.get("x.py") == b"x = 1\n", snap)

    # 6. every fixture edit names text that exists
    for repo in eval_suite._bug_repos():
        for group in ("fix", "bad"):
            for change in repo[group]:
                path = change["path"]
                body = repo["files"].get(path, "")
                gate("%s/%s edit target exists" % (repo["name"], group),
                     path in repo["files"] and change["old"] in body,
                     (path, change["old"][:40]))
    poly = eval_suite._polyglot_files()
    gate("polyglot fixture keeps a binary file",
         isinstance(poly.get("poly/blob.bin"), bytes))
    gate("polyglot fixture spans more than Python",
         any(not name.endswith(".py") for name in poly))

    # 7. the canary must not surface from a comment
    canary_src = ("def f(x):\n    # %s\n    return x + 1\n"
                  % eval_suite.CANARY)
    import explain
    report = explain.analyze_source(canary_src, "canary.py")
    gate("a comment canary does not leak into facts",
         eval_suite.CANARY not in json.dumps(report))

    # 8. determinism
    a = json.dumps(explain.analyze_source(
        eval_suite._patterns_source(), "p.py"), sort_keys=True)
    b = json.dumps(explain.analyze_source(
        eval_suite._patterns_source(), "p.py"), sort_keys=True)
    gate("explain is deterministic on the pattern fixture", a == b)

    # 9. small normalisations used by the scorer
    gate("nested function normalises to function",
         eval_suite.Suite._norm_kind("nested function") == "function")
    gate("a decorator object is compared by its text",
         eval_suite.Suite._dec_text({"text": "x", "kind": "named"}) == "x")

    # 10. an outcome serialises without losing its interval
    rate = eval_suite._rate("x", "cat", 1, 2)
    again = json.loads(json.dumps(rate.as_dict()))
    gate("outcome round trips with its interval",
         again["meta"]["ci95"] == rate.meta["ci95"], again)

    print("EVAL-SUITE-DONE %d/%d" % (TOTAL - FAIL, TOTAL))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
