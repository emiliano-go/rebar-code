"""Reproducible before/after measurement for shapegen's complex and repair paths.

No checkpoint and no corpus: every number here is deterministic and can be
re-derived from this checkout plus a Python tree, so the table in
``docs/MEASUREMENTS.md`` is a command, not a memory.

    python3 codegen/shapegen_bench.py --root . --root /usr/lib/python3.14 \
        --out /var/tmp/shapegen-bench.json

Three sections:

  coverage  legacy slots against complex slots on the same shapes (isolates
            the slot derivation), then complex on the uncapped tree with
            classes (what the tree offers, not a model claim).
  fills     deterministic generators through ``fill_shape``: identity is the
            negative control (no substitution), empty/mutant are invalid
            code, retry is the step-gated loop standing in for a model that
            gets a second attempt. Each is run with repair budgets 0 and 16,
            so "before" and "after" are the same code path with a knob.
  invariants  a filled result claimed as solved must parse and differ from
            the original, an identity fill must never be called solved, and
            two runs of the same configuration must agree byte for byte.

Exit code 0 means every invariant held.
"""
import argparse
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import shapegen  # noqa: E402

KINDS = {"route", "method", "function"}
ALL_KINDS = KINDS | {"class"}
COVER_KEYS = ("shapes", "shapes_with_slots", "slots", "slots_multiline",
              "slots_nested", "slots_signature", "slots_class", "async",
              "class", "route", "method", "function")


def _coverage(root, limit, include_classes, max_statements, slot_mode):
    shapes, skipped = shapegen.discover([root], include_classes=include_classes)
    kinds = ALL_KINDS if include_classes else KINDS
    rows, stats = shapegen.coverage(
        shapes, kinds, max_statements=max_statements, limit=limit,
        slot_mode=slot_mode)
    out = {key: stats.get(key, 0) for key in COVER_KEYS}
    out["discovered"] = len(shapes)
    out["skipped_files"] = skipped
    return out, rows


def coverage_section(roots, limit):
    rows = []
    for root in roots:
        legacy, legacy_rows = _coverage(root, limit, False, 12, "lines")
        same, same_rows = _coverage(root, limit, False, 12, "complex")
        uncapped, _ = _coverage(root, limit, True, 0, "complex")
        # Same shapes, so the rows line up: same_set_new_shapes is how many
        # definitions the legacy path found nothing in and the complex
        # derivation fills.
        rows.append({
            "root": root,
            "legacy": legacy,
            "complex_same_set": same,
            "complex_uncapped": uncapped,
            "same_set_new_shapes": sum(
                1 for old, new in zip(legacy_rows, same_rows)
                if not old["slots"] and new["slots"]),
            "same_set_slot_gain": same["slots"] - legacy["slots"],
            "same_set_shapes_gain": (same["shapes_with_slots"]
                                     - legacy["shapes_with_slots"]),
            "uncapped_slot_gain": uncapped["slots"] - legacy["slots"],
        })
    return rows


def edit_literal(text):
    """A structure-preserving substitute: change one literal value.

    The ladder blanks strings and numbers for ``structure``, so this is a
    real substitution that must stay on the structure rung and fall at
    ``literal``/``exact`` - the honest shape of a small correct edit. A
    statement with no literal has no such substitute and is returned as is.
    """
    match = re.search(r"(?<![\w.])\d+(?![\w.])", text)
    if match:
        return text[:match.start()] + str(int(match.group()) + 1) + \
            text[match.end():]
    match = re.search(r'"([^"\n]*)"', text) or re.search(r"'([^'\n]*)'", text)
    if match:
        return text[:match.start()] + '"' + match.group(1) + '_x"' + \
            text[match.end():]
    return text


def generator_named(kind):
    """Deterministic fill sources; attempt 1 exists only for ``retry``."""
    def gen(_shape, slot, fills, attempt):
        if kind == "identity":
            return slot.text if attempt == 0 else None
        if kind == "empty":
            return "" if attempt == 0 else None
        if kind == "mutant":
            # every second slot loses its statement, the rest are untouched
            if attempt:
                return None
            return "" if len(fills) % 2 == 0 else slot.text
        if kind == "literal":
            return edit_literal(slot.text) if attempt == 0 else None
        if kind == "mixed":
            # half real substitutes, half deletions: repair has to tell them
            # apart, revert only the deletions and keep the good edits
            if attempt:
                return None
            return edit_literal(slot.text) if len(fills) % 2 == 0 else ""
        if kind == "retry":
            # a first attempt that breaks parse, a second that is the truth:
            # the stand-in for an AST-feedback retry without a model
            return "" if attempt == 0 else (slot.text if attempt == 1 else None)
        if kind == "invalid":
            return "def (" if attempt == 0 else None
        raise ValueError(kind)
    return gen


def fill_section(roots, shapes_per_root, slots_per_shape):
    rows = []
    for root in roots:
        shapes, _skipped = shapegen.discover([root])
        shapes = [s for s in shapes if s.kind in KINDS]
        shapes = [s for s in shapes
                  if shapegen.slots_for(s, mode="complex")][:shapes_per_root]
        for kind in ("identity", "empty", "mutant", "literal", "mixed",
                     "retry", "invalid"):
            for budget in (0, 16):
                for verify, attempts in ((False, 1), (True, 2)):
                    row = {"root": root, "generator": kind, "repair_budget":
                           budget, "verify_steps": verify,
                           "max_attempts": attempts, "shapes": 0, "slots": 0,
                           "parse": 0, "structure": 0, "literal": 0,
                           "exact": 0,
                           "solved": 0, "unchanged_slots": 0,
                           "reverted": 0, "repair_tries": 0,
                           "repaired": 0, "refused": 0,
                           "repaired_unchanged": 0}
                    for shape in shapes:
                        slots = shapegen.slots_for(
                            shape, mode="complex")[:slots_per_shape]
                        fills, graded, log = shapegen.fill_shape(
                            shape, generator_named(kind), slots=slots,
                            repair_budget=budget, max_attempts=attempts,
                            verify_steps=verify)
                        row["shapes"] += 1
                        row["slots"] += len(slots)
                        for key in ("parse", "structure", "literal", "exact"):
                            row[key] += 1 if graded.get(key) else 0
                        row["solved"] += 1 if log["solved"] else 0
                        row["unchanged_slots"] += log["unchanged"]
                        row["reverted"] += len(log["reverted"])
                        if log["repair"]:
                            row["repair_tries"] += log["repair"]["tries"]
                            row["repaired"] += 1 if log["repair"][
                                "improved"] else 0
                            row["repaired_unchanged"] += 1 if log["repair"][
                                "repaired_unchanged"] else 0
                        row["refused"] += 0 if graded.get("parse") else 1
                        # No fabricated hit: a claimed solve must parse and
                        # must have changed at least one slot.
                        if log["solved"] and not (graded.get("structure")
                                                  and log["changed"] > 0):
                            row.setdefault("invariant_failures", []).append(
                                shape.qualname)
                    rows.append(row)
    return rows


def invariant_section(roots, shapes_per_root, slots_per_shape):
    """Determinism plus the negative controls, stated as pass/fail checks."""
    checks = []
    root = roots[0]
    shapes, _ = shapegen.discover([root])
    shapes = [s for s in shapes if s.kind in KINDS
              and shapegen.slots_for(s, mode="complex")][:shapes_per_root]

    def digest(kind, budget):
        h = hashlib.sha256()
        for shape in shapes:
            slots = shapegen.slots_for(shape, mode="complex")[:slots_per_shape]
            fills, graded, log = shapegen.fill_shape(
                shape, generator_named(kind), slots=slots,
                repair_budget=budget, max_attempts=2, verify_steps=True)
            h.update(json.dumps([shape.qualname,
                                 [(s.text, t) for s, t in fills],
                                 graded, log], sort_keys=True).encode())
        return h.hexdigest()

    checks.append({"check": "determinism mutant b16",
                   "ok": digest("mutant", 16) == digest("mutant", 16)})
    checks.append({"check": "determinism retry b16",
                   "ok": digest("retry", 16) == digest("retry", 16)})

    identity_ok, identity_unchanged = True, 0
    for shape in shapes:
        slots = shapegen.slots_for(shape, mode="complex")[:slots_per_shape]
        _fills, graded, log = shapegen.fill_shape(
            shape, generator_named("identity"), slots=slots,
            repair_budget=16, max_attempts=1, verify_steps=True)
        identity_unchanged += log["unchanged"]
        identity_ok &= bool(graded.get("structure")) and not log["solved"]
    checks.append({"check": "identity never counts as solved",
                   "ok": identity_ok,
                   "unchanged_slots": identity_unchanged})

    invalid_ok = True
    for shape in shapes:
        slots = shapegen.slots_for(shape, mode="complex")[:slots_per_shape]
        _fills, graded, log = shapegen.fill_shape(
            shape, generator_named("invalid"), slots=slots,
            repair_budget=0, max_attempts=1, verify_steps=False)
        invalid_ok &= not graded.get("parse") and not log["solved"]
    checks.append({"check": "invalid-only fill is refused, not hit",
                   "ok": invalid_ok})

    mixed_ok, mixed_solved = True, 0
    for shape in shapes:
        slots = shapegen.slots_for(shape, mode="complex")[:slots_per_shape]
        _fills, graded, log = shapegen.fill_shape(
            shape, generator_named("mixed"), slots=slots,
            repair_budget=16, max_attempts=1, verify_steps=False)
        # Structure is the claim repair must always restore; a shape whose
        # only editable slot had no literal is honestly unchanged, so the
        # count of real substitutions is reported, not required per shape.
        mixed_ok &= bool(graded.get("structure"))
        mixed_solved += 1 if log["solved"] else 0
    checks.append({"check": "mixed repair restores the AST gate",
                   "ok": mixed_ok, "solved": mixed_solved})
    return checks


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", action="append", required=True,
                    help="Python tree to measure; repeatable")
    ap.add_argument("--limit", type=int, default=2000,
                    help="shapes per root for coverage")
    ap.add_argument("--fill-shapes", type=int, default=60)
    ap.add_argument("--fill-slots", type=int, default=10)
    ap.add_argument("--out", default="/var/tmp/shapegen-bench.json")
    args = ap.parse_args(argv)

    result = {
        "roots": args.root,
        "limit": args.limit,
        "coverage": coverage_section(args.root, args.limit),
        "fills": fill_section(args.root, args.fill_shapes, args.fill_slots),
        "invariants": invariant_section(args.root, args.fill_shapes,
                                        args.fill_slots),
    }
    result["invariants"].append({
        "check": "no fill claims solved without the AST gate",
        "ok": all(not row.get("invariant_failures")
                  for row in result["fills"])})
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, sort_keys=True)

    print("coverage (limit %d/root)" % args.limit)
    print("%-34s %8s %8s %8s %8s %8s" % ("root", "legacy", "complex", "ml", "nst",
                                        "sig"))
    for row in result["coverage"]:
        print("%-34s %8d %8d %8d %8d %8d" % (
            os.path.basename(row["root"].rstrip("/")) or row["root"],
            row["legacy"]["slots"], row["complex_same_set"]["slots"],
            row["complex_same_set"]["slots_multiline"],
            row["complex_same_set"]["slots_nested"],
            row["complex_same_set"]["slots_signature"]))
    print("fills: %d configurations; invariants: %d/%d" % (
        len(result["fills"]),
        sum(1 for c in result["invariants"] if c["ok"]),
        len(result["invariants"])))
    for check in result["invariants"]:
        print("  %-38s %s" % (check["check"], "ok" if check["ok"] else "FAIL"))
    print("BENCH-DONE %s" % args.out)
    return 0 if all(c["ok"] for c in result["invariants"]) else 1


if __name__ == "__main__":
    sys.exit(main())
