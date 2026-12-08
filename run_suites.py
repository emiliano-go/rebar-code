#!/usr/bin/env python3
"""Run every regression suite and report a table.

    python3 run_suites.py            # the fast suites
    python3 run_suites.py --heavy    # also the ones that need the Lean toolchain
    python3 run_suites.py -k sync    # only suites whose name contains "sync"

A suite is any ``*_test.py`` in the packages below. Each runs as its own
process, and the last line it prints is the verdict reported, because every
suite here ends with one.

Exit code 0 means every suite exited 0.
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SUITE_DIRS = ["model", "codegen", "training", "research"]
ROOT_SUITES = []

# Suites that need an external toolchain, a checkpoint or many minutes: opt in.
HEAVY = set()

# Not suites, whatever they are named: `widen_test.py` is an experiment that
# trains a model, kept for the record in research/.
SKIP = {"widen_test.py"}

TIMEOUT = 900


def discover(heavy, pattern):
    out = []
    for name in ROOT_SUITES:
        path = os.path.join(HERE, name)
        if os.path.exists(path):
            out.append(path)
    for d in SUITE_DIRS:
        base = os.path.join(HERE, d)
        if not os.path.isdir(base):
            continue
        for name in sorted(os.listdir(base)):
            if name.endswith("_test.py"):
                out.append(os.path.join(base, name))
    return [p for p in out
            if os.path.basename(p) not in SKIP
            and (heavy or os.path.basename(p) not in HEAVY)
            and (not pattern or pattern in os.path.basename(p))]


def run_suite(path):
    """Run one suite; return (ok, verdict, stdout, seconds)."""
    started = time.time()
    try:
        r = subprocess.run([sys.executable, path], cwd=HERE,
                           capture_output=True, text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return False, "timed out after %ds" % TIMEOUT, "", time.time() - started
    except OSError as exc:
        return False, "%s: %s" % (type(exc).__name__, exc), "", time.time() - started
    lines = (r.stdout or "").strip().splitlines()
    verdict = lines[-1] if lines else (r.stderr or "").strip()[-200:] or "(no output)"
    return r.returncode == 0, verdict, r.stdout or "", time.time() - started


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--heavy", action="store_true",
                    help="also the suites that need an external toolchain")
    ap.add_argument("-k", dest="pattern", default="", help="name filter")
    args = ap.parse_args(argv)

    suites = discover(args.heavy, args.pattern)
    if not suites:
        print("no suites selected")
        return 1

    rows = []
    for path in suites:
        name = os.path.relpath(path, HERE)
        ok, verdict, stdout, secs = run_suite(path)
        rows.append((name, ok, verdict, secs))
        if not ok:
            print("--- %s output ---" % name)
            print(stdout.rstrip())

    width = max(len(r[0]) for r in rows)
    for name, ok, verdict, secs in rows:
        print("%-*s  %-4s %6.1fs  %s" % (width, name, "ok" if ok else "FAIL",
                                        secs, verdict))
    passed = sum(1 for r in rows if r[1])
    print("%d/%d suites passed" % (passed, len(rows)))
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
