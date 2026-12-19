"""The bounded process helper: statuses, caps, stdin and the group kill.

The group kill is the one that is easy to get wrong and expensive to miss:
``subprocess.run(timeout=...)`` kills the child it started, then waits for the
pipe, so a grandchild that inherited stdout keeps the caller waiting long
after the deadline. The check here starts a background grandchild that would
write a marker two seconds later, times the run out at half a second, and then
waits past the marker's moment to prove it never happened.

Run: python3 codegen/proc_test.py
"""
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import proc  # noqa: E402

PASS = []
FAIL = []


def check(name, got, want):
    ok = got == want
    (PASS if ok else FAIL).append(name)
    print("%s %s%s" % ("PASS" if ok else "FAIL", name,
                      "" if ok else "  got %r want %r" % (got, want)))


def check_true(name, cond, note=""):
    ok = bool(cond)
    (PASS if ok else FAIL).append(name)
    print("%s %s%s" % ("PASS" if ok else "FAIL", name,
                      "" if ok else "  [%s]" % str(note)[:300]))


def check_result():
    done = proc.execute([sys.executable, "-c",
                         "import sys;print('out');sys.stderr.write('err')"], 10)
    check("result: exit code", done["exit_code"], 0)
    check("result: stdout", done["stdout"], "out\n")
    check("result: stderr", done["stderr"], "err")
    check("result: no truncation", done["stdout_dropped"], 0)
    done = proc.execute([sys.executable, "-c", "raise SystemExit(3)"], 10)
    check("result: a nonzero exit is data, not an exception",
          done["exit_code"], 3)


def check_stdin():
    done = proc.execute([sys.executable, "-c",
                         "import sys;print(repr(sys.stdin.read()))"], 10)
    check("stdin: closed by default", done["stdout"], "''\n")
    done = proc.execute([sys.executable, "-c",
                         "import sys;print(repr(sys.stdin.read()))"], 10,
                        stdin=b"hello\n")
    check("stdin: bytes are delivered", done["stdout"], "'hello\\n'\n")
    with tempfile.NamedTemporaryFile("wb", delete=False) as fh:
        fh.write(b"from a file\n")
        path = fh.name
    try:
        done = proc.execute([sys.executable, "-c",
                             "import sys;print(sys.stdin.read().strip())"],
                            10, stdin=path)
        check("stdin: a file path is delivered", done["stdout"],
              "from a file\n")
    finally:
        os.unlink(path)


def check_output_cap():
    done = proc.execute([sys.executable, "-c", "print('x' * 1000000)"], 20,
                        out_cap=4096)
    check_true("cap: stdout is bounded", len(done["stdout"]) <= 4096,
               len(done["stdout"]))
    check_true("cap: the dropped bytes are counted",
               done["stdout_dropped"] > 900000, done["stdout_dropped"])
    check("cap: captured plus dropped is the true total",
          done["stdout_bytes"] + done["stdout_dropped"],
          done["stdout_total_bytes"])
    done = proc.execute([sys.executable, "-c",
                         "import sys;sys.stderr.write('e' * 1000000)"], 20,
                        err_cap=1024)
    check_true("cap: stderr is bounded", len(done["stderr"]) <= 1024,
               len(done["stderr"]))
    check("cap: stderr total is the true count",
          done["stderr_bytes"] + done["stderr_dropped"],
          done["stderr_total_bytes"])


def check_timeout():
    started = time.monotonic()
    done = proc.execute([sys.executable, "-c", "while True: pass"], 0.5)
    elapsed = time.monotonic() - started
    check("timeout: flagged", done["timed_out"], True)
    check_true("timeout: returns near the deadline", elapsed < 5.0,
               "%.2fs" % elapsed)


def check_group_kill():
    with tempfile.TemporaryDirectory() as tmp:
        marker = os.path.join(tmp, "late.txt")
        script = ("(sleep 2; echo late > %s) & wait" % marker)
        done = proc.execute(["/bin/bash", "--noprofile", "--norc", "-c",
                             script], 0.5)
        check("group kill: the run timed out", done["timed_out"], True)
        time.sleep(2.4)
        check("group kill: the grandchild never wrote its marker",
              os.path.exists(marker), False)


def check_signal():
    done = proc.execute(["/bin/bash", "--noprofile", "--norc", "-c",
                         "kill -TERM $$"], 10)
    check("signal: no exit code", done["exit_code"], None)
    check("signal: named", done["signal"], "SIGTERM")


def check_env_cwd():
    with tempfile.TemporaryDirectory() as tmp:
        env = {"PATH": "/usr/bin:/bin", "MARKER": "kept"}
        done = proc.execute([sys.executable, "-c",
                             "import os;print(os.getcwd());"
                             "print(os.environ.get('MARKER'))"], 10,
                            cwd=tmp, env=env)
        check("env: the given cwd is used", done["stdout"].splitlines()[0],
              os.path.realpath(tmp))
        check("env: the given env is used", done["stdout"].splitlines()[1],
              "kept")


def check_missing_executable():
    try:
        proc.execute(["/nonexistent/proc-test"], 5)
        raised = False
    except OSError:
        raised = True
    check("missing: an absent executable raises OSError", raised, True)


def main():
    check_result()
    check_stdin()
    check_output_cap()
    check_timeout()
    check_group_kill()
    check_signal()
    check_env_cwd()
    check_missing_executable()
    total = len(PASS) + len(FAIL)
    print("PROC-DONE %d/%d" % (len(PASS), total))
    if FAIL:
        print("failed: " + ", ".join(FAIL[:10]))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
