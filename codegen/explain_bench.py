#!/usr/bin/env python3
"""Before/after: the base outline handler vs the explain extractor.

    python3 codegen/explain_bench.py [--base /path/to/rebar]

"Before" is ``rebar_code.outline`` from the base checkout, called exactly as
the gate calls it (``outline <path>`` with no archive loaded). It sees only the
top-level classes and functions of a module: a class carries its method *names*,
a function an argument *count*.

"After" is ``codegen/explain.outline_source`` / ``analyze_source``: every
definition including methods and nested ones, with signature, parameter kinds,
annotations and defaults, return, docstring or an explicit "unavailable",
decorators, bases, async, generator, captures, recursion, complexity, patterns
and line-level notes.

Counts only: no model, no checkpoint, no GPU. Each number is computed from the
fixture corpus in ``codegen/fixtures/``, so the table is reproducible.
"""
import argparse
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import explain  # noqa: E402

FIXTURES = os.path.join(HERE, "fixtures")
DEFAULT_BASE = os.path.join(os.path.dirname(ROOT), "rebar")


def load_base(path):
    """Import rebar_code from a base checkout without a package install."""
    module_path = os.path.join(path, "tool_system", "rebar_code.py")
    if not os.path.isfile(module_path):
        return None, module_path
    sys.path.insert(0, os.path.dirname(module_path))
    spec = importlib.util.spec_from_file_location("base_rebar_code",
                                                  module_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, module_path


def fixtures():
    for name in sorted(os.listdir(FIXTURES)):
        if not name.endswith(".py"):
            continue
        path = os.path.join(FIXTURES, name)
        with open(path, encoding="utf-8") as fh:
            yield name, path, fh.read()


def base_counts(base, path):
    """What the base outline returns for one file, as counts."""
    if base is None:
        return None
    rep = base.outline(None, "outline " + path)
    if not isinstance(rep, dict) or rep.get("status") != "done":
        return {"definitions": 0, "classes": 0, "functions": 0,
                "methods_as_defs": 0, "signatures": 0, "param_detail": 0,
                "returns": 0, "docs": 0, "decorators": 0, "bases": 0,
                "async": 0, "nested": 0, "patterns": 0, "line_notes": 0}
    classes = rep.get("classes") or []
    functions = rep.get("functions") or []
    return {
        "definitions": len(classes) + len(functions),
        "classes": len(classes),
        "functions": len(functions),
        "methods_as_defs": 0,          # methods are names inside a class only
        "signatures": 0,              # no signature is returned at all
        "param_detail": 0,            # one argument count, no kinds/annotations
        "returns": 0,
        "docs": 0,                    # one module docstring, none per definition
        "decorators": 0,
        "bases": 0,
        "async": 0,
        "nested": 0,
        "patterns": 0,
        "line_notes": 0,
    }


def after_counts(source, name):
    """What the explain extractor returns for one file, as counts."""
    rep = explain.analyze_source(source, name)
    out = explain.outline_source(source, name)
    defs = rep["definitions"]
    return {
        "definitions": len(defs),
        "classes": rep["summary"]["classes"],
        "functions": rep["summary"]["functions"],
        "methods_as_defs": rep["summary"]["methods"],
        "signatures": sum(1 for d in defs if d["signature"]),
        "param_detail": sum(1 for d in defs if d["params"]),
        "returns": sum(1 for d in defs if d["returns"]),
        "docs": sum(1 for d in defs if d["docstring"]),
        "undocumented_labelled": sum(1 for d in defs
                                    if d["docstring"] is None
                                    and d["purpose_status"] == "unavailable"),
        "decorators": sum(1 for d in defs if d["decorators"]),
        "bases": sum(1 for d in defs if d["bases"]),
        "async": rep["summary"]["async"],
        "nested": sum(1 for d in defs if d["is_nested"]),
        "patterns": sum(len(d["patterns"]) for d in defs),
        "line_notes": sum(len(d["line_notes"]) for d in defs)
        + len(rep["line_notes"]),
        "outline_classes": len(out["classes"]),
        "outline_functions": len(out["functions"]),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=DEFAULT_BASE,
                    help="base rebar checkout (default: %(default)s)")
    args = ap.parse_args(argv)
    base, module_path = load_base(args.base)
    if base is None:
        print("base unavailable at %s: the 'before' column is omitted, the "
              "'after' column is unaffected" % module_path)
    else:
        print("base: %s" % module_path)
    rows_before, rows_after = {}, {}
    per_file = []
    for name, path, source in fixtures():
        b = base_counts(base, path)
        a = after_counts(source, name)
        per_file.append((name, b, a))
        if b:
            for key, value in b.items():
                rows_before[key] = rows_before.get(key, 0) + value
        for key, value in a.items():
            rows_after[key] = rows_after.get(key, 0) + value
    print("\nper file: definitions found")
    print("  %-28s %8s %8s" % ("fixture", "before", "after"))
    for name, b, a in per_file:
        print("  %-28s %8s %8d" % (
            name, "-" if b is None else b["definitions"], a["definitions"]))
    print("\ncorpus totals")
    keys = ["definitions", "classes", "functions", "methods_as_defs",
            "signatures", "param_detail", "returns", "docs",
            "undocumented_labelled", "decorators", "bases", "async",
            "nested", "patterns", "line_notes"]
    print("  %-24s %10s %10s" % ("fact", "before", "after"))
    for key in keys:
        print("  %-24s %10s %10d" % (
            key, "-" if base is None else rows_before.get(key, 0),
            rows_after.get(key, 0)))
    print("\ncorpus: %d definitions, %d patterns, %d line notes, max "
          "cyclomatic %d" % (
              rows_after["definitions"], rows_after["patterns"],
              rows_after["line_notes"],
              max(explain.analyze_source(src, name)["summary"]["max_cyclomatic"]
                  for name, _path, src in fixtures())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
