"""Reproducible measurements for the sandbox: latency, caps, and RSS.

Every number is measured here, not inherited from a claim:

  * latency is the median of five runs of a trivial snippet per language;
  * the cap rows show what the limit did (timeout requested vs observed,
    bytes captured vs dropped, allocation succeeded vs refused);
  * RSS is the peak of the child tree, read from RUSAGE_CHILDREN in a fresh
    bench process per case so an earlier heavy run cannot set the maximum.

Run: python3 codegen/runner_bench.py
"""
import json
import os
import resource
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import runner  # noqa: E402

REPEATS = 5

CASES = {
    "python-start": {"code": "pass"},
    "bash-start": {"language": "bash", "code": "true"},
    "node-start": {"language": "node", "memory_mb": 2048, "code": "0"},
    "ruby-start": {"language": "ruby", "code": "puts 1"},
    "sql-start": {"language": "sql", "code": "select 1;"},
    "ts-start": {"language": "typescript", "memory_mb": 2048,
                 "code": "const x: number = 1; console.log(x)"},
    "rust-start": {"language": "rust", "memory_mb": 2048,
                   "code": "fn main() {}"},
    "java-start": {"language": "java", "memory_mb": 2048,
                   "code": "public class Main { public static void main"
                           "(String[] a) {} }"},
    "alloc-64mb": {"code": (
        "a = 'x' * (64 * 1024 * 1024)\n"
        "print('allocated', len(a))\n"
        "print('VmHWM', [l for l in open('/proc/self/status') if l.startswith('VmHWM')][0].split()[1])"),
                   "memory_mb": 512},
    "alloc-over-limit": {"code": (
        "try:\n"
        "    a = 'x' * (200 * 1024 * 1024)\n"
        "except MemoryError:\n"
        "    print('refused MemoryError')\n"
        "print('VmHWM', [l for l in open('/proc/self/status') if l.startswith('VmHWM')][0].split()[1])"),
                         "memory_mb": 128},
    "output-2mb-cap-32k": {"code": "print('x' * 2000000)", "output_kb": 32},
    "timeout-1s": {"code": "while True: pass", "timeout_s": 1},
    "fork-bomb": {"language": "bash", "timeout_s": 2, "memory_mb": 256,
                  "code": ":(){ :|:& };:\nwait"},
}


def latency(name):
    times = []
    last = None
    for _ in range(REPEATS):
        started = time.monotonic()
        last = runner.run(**CASES[name])
        times.append((time.monotonic() - started) * 1000)
    return {"case": name, "status": last["status"],
            "median_ms": round(statistics.median(times), 1),
            "min_ms": round(min(times), 1), "max_ms": round(max(times), 1),
            "peak_rss_mb": None,
            "note": last["isolation"].get("engine", "")}


def rss_case(name):
    """One case in a fresh process, so RUSAGE_CHILDREN is only this run."""
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    result = runner.run(**CASES[name])
    after = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    note = []
    if result["status"] == "timeout":
        note.append("deadline %ss -> %d ms"
                    % (CASES[name].get("timeout_s"), result["duration_ms"]))
    if result["stdout_truncated"]:
        note.append("captured %d B, dropped %d B"
                    % (result["stdout_bytes"], result["stdout_dropped"]))
    if result["status"] == "error" and "MemoryError" in result["stderr"]:
        note.append("MemoryError")
    for line in result["stdout"].splitlines():
        if line.startswith("allocated ") or line.startswith("refused "):
            note.append(line.strip())
    hwm = None
    for line in result["stdout"].splitlines():
        if line.startswith("VmHWM "):
            hwm = round(int(line.split()[1]) / 1024, 1)
            note.append("VmHWM %s MiB (self-reported)" % hwm)
    return {"case": name, "status": result["status"],
            "median_ms": result["duration_ms"], "min_ms": None,
            "max_ms": None,
            "peak_rss_mb": hwm if hwm is not None
            else round(max(0, after - before) / 1024, 1),
            "note": "; ".join(note)}


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--case":
        print(json.dumps(rss_case(sys.argv[2])))
        return 0
    rows = []
    info = runner.runtime_info()
    for name, language in (("python-start", "python"),
                           ("bash-start", "bash"),
                           ("node-start", "node"),
                           ("ruby-start", "ruby"),
                           ("sql-start", "sql"),
                           ("ts-start", "typescript"),
                           ("rust-start", "rust"),
                           ("java-start", "java")):
        if not info.get(language, {}).get("available"):
            continue
        rows.append(latency(name))
    for name in ("alloc-64mb", "alloc-over-limit", "output-2mb-cap-32k",
                 "timeout-1s", "fork-bomb"):
        done = subprocess.run([sys.executable, __file__, "--case", name],
                              capture_output=True, text=True, timeout=120)
        try:
            rows.append(json.loads(done.stdout.strip().splitlines()[-1]))
        except (ValueError, IndexError):
            rows.append({"case": name, "status": "bench-failed",
                         "median_ms": None, "min_ms": None, "max_ms": None,
                         "peak_rss_mb": None,
                         "note": (done.stderr or "")[-200:]})
    print("| case | status | ms (median/min/max) | peak child RSS MiB | note |")
    print("|---|---|---|---|---|")
    for row in rows:
        span = "%s" % row["median_ms"]
        if row["min_ms"] is not None:
            span = "%s / %s / %s" % (row["median_ms"], row["min_ms"],
                                    row["max_ms"])
        print("| %s | %s | %s | %s | %s |" % (
            row["case"], row["status"], span,
            "" if row["peak_rss_mb"] is None else row["peak_rss_mb"],
            row["note"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
