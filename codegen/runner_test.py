"""The sandbox's behavior, case by case.

The runner is the one component that executes untrusted text, so every case
here is an adversarial one: an infinite loop, a fork bomb, output that never
ends, a write outside the workspace, a symlink pointed at the host, a network
connect, a program that reads stdin, a self-signal, a shell metacharacter, and
malformed code. Each check asserts both the outcome (status, exit code, cap)
and the containment (nothing left running, nothing written on the host).

A host without bubblewrap still runs these: the isolation checks then assert
the engine that was actually used rather than skipping, because the reply has
to stay honest either way.

Run: python3 codegen/runner_test.py
"""
import concurrent.futures
import os
import shutil
import socket
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import runner  # noqa: E402

PASS = []
FAIL = []


def check(name, got, want):
    ok = got == want
    (PASS if ok else FAIL).append(name)
    print("%s %s%s" % ("PASS" if ok else "FAIL", name,
                      "" if ok else "  got %r want %r" % (got, want)))
    return ok


def check_true(name, cond, note=""):
    ok = bool(cond)
    (PASS if ok else FAIL).append(name)
    print("%s %s%s" % ("PASS" if ok else "FAIL", name,
                      "" if ok else "  [%s]" % str(note)[:300]))
    return ok


def snippet(name, **kwargs):
    result = runner.run(**kwargs)
    print("  (%s: %s)" % (name, runner.summary(result)))
    return result


# --- the normal path --------------------------------------------------------

def check_languages():
    out = snippet("python", code="print(6 * 7)")
    check("python: exits 0", out["status"], "done")
    check("python: stdout captured", out["stdout"], "42\n")
    check("python: stderr empty", out["stderr"], "")

    out = snippet("bash", language="bash", code="echo $((6 * 7))")
    check("bash: exits 0", out["status"], "done")
    check("bash: stdout captured", out["stdout"], "42\n")

    out = snippet("sh", language="sh", code="echo $((6 * 7))")
    check("sh: exits 0", out["status"], "done")
    check("sh: stdout captured", out["stdout"], "42\n")

    node = shutil.which("node")
    if node:
        out = snippet("node", language="node", memory_mb=2048,
                      code="console.log(6 * 7)")
        check("node: exits 0", out["status"], "done")
        check("node: stdout captured", out["stdout"], "42\n")
    else:
        print("  (node absent: interpreter check skipped, a refusal is tested)")
        out = snippet("node-missing", language="node", memory_mb=2048,
                      code="console.log(1)")
        check("node absent is refused, not faked",
              out["status"], "refused")

    out = snippet("command", language="command",
                  command=["/bin/echo", "direct"])
    check("command: a list is exec'd", out["stdout"], "direct\n")

    out = runner.run(code="print(1)", files={"data.txt": "hello\n"})
    check("files: the caller's file is in the workspace",
          runner.run(code="print(open('data.txt').read().strip())",
                     files={"data.txt": "hello\n"})["stdout"], "hello\n")
    check("files: a good map runs", out["status"], "done")


# --- the deadline -----------------------------------------------------------

def check_timeout():
    started = time.monotonic()
    out = snippet("infinite", code="while True: pass", timeout_s=1)
    elapsed = time.monotonic() - started
    check("timeout: status is timeout", out["status"], "timeout")
    check("timeout: flagged", out["timed_out"], True)
    check_true("timeout: the deadline is honored, not awaited",
               1.0 <= elapsed <= 5.0, "%.2fs" % elapsed)
    out = snippet("after-timeout", code="print('still works')")
    check("timeout: the runner still works afterwards",
          out["stdout"], "still works\n")


# --- output -----------------------------------------------------------------

def check_output_caps():
    out = snippet("huge-stdout", code="print('x' * 2000000)", output_kb=32)
    check("output: huge stdout still exits 0", out["status"], "done")
    check_true("output: stdout is capped", len(out["stdout"]) <= 32 * 1024,
               len(out["stdout"]))
    check("output: truncation is reported", out["stdout_truncated"], True)
    check_true("output: dropped bytes are counted",
               out["stdout_dropped"] > 1000000, out["stdout_dropped"])
    check("output: captured plus dropped is the true total",
          out["stdout_bytes"] + out["stdout_dropped"],
          out["stdout_total_bytes"])
    out = snippet("huge-stderr", output_kb=8, code=(
        "import sys\n"
        "for _ in range(100000): sys.stderr.write('e' * 100 + '\\n')\n"))
    check("output: huge stderr still exits 0", out["status"], "done")
    check_true("output: stderr is capped", len(out["stderr"]) <= 8 * 1024,
               len(out["stderr"]))
    check("output: stderr truncation is reported",
          out["stderr_truncated"], True)


# --- memory and processes ---------------------------------------------------

def check_memory():
    out = snippet("memory", memory_mb=128,
                  code="a = 'x' * (200 * 1024 * 1024); print(len(a))")
    check("memory: the allocation fails instead of succeeding",
          out["status"], "error")
    check_true("memory: the failure is a MemoryError",
               "MemoryError" in out["stderr"], out["stderr"][-200:])
    out = snippet("memory-small", memory_mb=128,
                  code="a = 'x' * (8 * 1024 * 1024); print(len(a))")
    check("memory: a fitting allocation still runs", out["status"], "done")


def check_fork_bomb():
    started = time.monotonic()
    out = snippet("fork-bomb", language="bash", timeout_s=2, memory_mb=256,
                  code=":(){ :|:& };:\nwait")
    elapsed = time.monotonic() - started
    check_true("fork bomb: the run is bounded",
               out["status"] in ("done", "error", "timeout"), out["status"])
    check_true("fork bomb: returns near the deadline, not after it",
               elapsed < 15.0, "%.2fs" % elapsed)
    out = snippet("after-fork-bomb", code="print('alive')")
    check("fork bomb: the host and the runner survive",
          out["stdout"], "alive\n")


# --- filesystem -------------------------------------------------------------

def check_filesystem():
    out = snippet("write-outside",
                  code="open('/usr/runner-test-pwn', 'w').write('x')")
    check("fs: a write outside the workspace fails", out["status"], "error")
    check_true("fs: the failure is the sandbox's",
               "Read-only file system" in out["stderr"]
               or "Permission denied" in out["stderr"], out["stderr"][-200:])
    check("fs: nothing was written", os.path.exists("/usr/runner-test-pwn"),
          False)

    out = snippet("symlink-escape", code=(
        "import os\n"
        "os.symlink('/usr', 'esc')\n"
        "open('esc/runner-test-pwn', 'w').write('x')\n"))
    check("fs: a symlink out of the workspace is still read-only",
          out["status"], "error")
    check("fs: the symlink target is untouched",
          os.path.exists("/usr/runner-test-pwn"), False)

    marker = "runner-test-%d" % os.getpid()
    out = snippet("private-tmp", code=(
        "open('/tmp/%s', 'w').write('x')\nprint('wrote')" % marker))
    check("fs: /tmp is writable inside the sandbox", out["stdout"], "wrote\n")
    check("fs: /tmp is private, the host does not see the file",
          os.path.exists("/tmp/" + marker), False)

    for rel in ("../escape.txt", "/tmp/escape.txt", "a/../../escape.txt"):
        out = runner.run(code="print(1)", files={rel: "x"})
        check("fs: the file map refuses %r" % rel, out["status"], "refused")
        check("fs: refusal names the escape %r" % rel, out["reason"],
              "bad-files")


# --- network ----------------------------------------------------------------

def check_network():
    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    server.listen(4)
    port = server.getsockname()[1]
    stop = []

    def accept():
        server.settimeout(0.2)
        while not stop:
            try:
                conn, _ = server.accept()
                conn.sendall(b"pong")
                conn.close()
            except socket.timeout:
                continue
            except OSError:
                return

    thread = threading.Thread(target=accept)
    thread.start()
    code = ("import socket\n"
            "s = socket.socket(); s.settimeout(2)\n"
            "s.connect(('127.0.0.1', %d))\n"
            "print(s.recv(4).decode())\n" % port)
    try:
        out = snippet("net-blocked", code=code, timeout_s=5)
        check("network: blocked by default", out["status"], "error")
        check("network: isolation says blocked",
              out["isolation"].get("network"), "blocked")
        out = snippet("net-allowed", code=code, timeout_s=5, network=True)
        check("network: allowed only when asked", out["status"], "done")
        check("network: the connection really worked", out["stdout"],
              "pong\n")
    finally:
        stop.append(True)
        server.close()
        thread.join()


# --- stdin, signals, shell text ----------------------------------------------

def check_stdin():
    out = snippet("stdin-closed", code="print(input('? '))", timeout_s=3)
    check("stdin: closed stdin raises EOF instead of hanging",
          out["status"], "error")
    check_true("stdin: the error is EOFError", "EOFError" in out["stderr"],
               out["stderr"][-200:])
    out = snippet("stdin-text", code="print(input())", stdin="hello\n")
    check("stdin: text is delivered", out["stdout"], "hello\n")


def check_signals():
    out = snippet("self-sigterm",
                  code="import os, signal; os.kill(os.getpid(), signal.SIGTERM)")
    check_true("signals: a self-signal is reported as a death",
               out["status"] == "error"
               and out["exit_code"] in (-15, 143),
               (out["status"], out["exit_code"], out["signal"]))
    started = time.monotonic()
    out = snippet("ignore-term", language="bash", timeout_s=1,
                  code="trap '' TERM; while :; do sleep 0.1; done")
    check("signals: an ignored SIGTERM still ends at the deadline",
          out["status"], "timeout")
    check_true("signals: the kill was prompt",
               time.monotonic() - started < 6.0)


def check_shell():
    out = snippet("exec-list", language="command",
                  command=["/bin/echo", "hi; touch pwned"])
    check("shell: a list element is an argument, not a command",
          out["stdout"], "hi; touch pwned\n")
    out = runner.run(language="command", command="echo hi")
    check("shell: a string without shell=True is refused",
          out["status"], "refused")
    check("shell: the refusal names the reason", out["reason"],
          "shell-not-allowed")
    out = snippet("shell-opt-in", language="command", shell=True,
                  command="echo hi; echo pwned")
    check("shell: shell=True is the explicit opt-in",
          out["stdout"], "hi\npwned\n")


# --- malformed input --------------------------------------------------------

def check_malformed():
    out = snippet("syntax", code="def (")
    check("malformed: status is error", out["status"], "error")
    check("malformed: exit code is the interpreter's", out["exit_code"], 1)
    check_true("malformed: the diagnostic is kept",
               "SyntaxError" in out["stderr"], out["stderr"][-200:])
    for name, kwargs, reason in (
            ("unknown language", {"language": "cobol", "code": "x"},
             "unknown-language"),
            ("empty code", {"code": "   "}, "empty-code"),
            ("bad command", {"language": "command", "command": []},
             "bad-command"),
            ("node memory floor", {"language": "node", "code": "1",
                                   "memory_mb": 128},
             "memory-too-low-for-node"),
            ("remote dep without network",
             {"code": "print(1)", "deps": ["six"]}, "needs-network"),
            ("local dep outside",
             {"code": "print(1)", "deps": ["../rebar-code"]},
             "outside-workspace")):
        out = runner.run(**kwargs)
        check("malformed: %s is refused" % name, out["status"], "refused")
        check("malformed: %s names %s" % (name, reason), out["reason"], reason)


# --- policy and environment -------------------------------------------------

def check_env():
    name = "RUNNER_TEST_SECRET"
    old = os.environ.get(name)
    os.environ[name] = "leak"
    try:
        out = snippet("env-inherit",
                      code="import os; print(repr(os.environ.get('%s')))"
                           % name)
        check("env: the parent environment is not inherited",
              out["stdout"], "None\n")
        out = snippet("env-extra",
                      code="import os; print(os.environ.get('SAFE'),"
                           " os.environ.get('LD_PRELOAD'))",
                      env={"SAFE": "ok", "LD_PRELOAD": "/x"})
        check("env: an allowed name is passed, a loader name is not",
              out["stdout"], "ok None\n")
        out = snippet("env-home", code="import os; print(os.environ['HOME'])")
        check_true("env: HOME is inside the workspace",
                   os.path.basename(out["stdout"].strip()) == "home",
                   out["stdout"])
    finally:
        if old is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old


def check_deps():
    files = {"pkg/__init__.py": "", "pkg/dep.py": "VALUE = 7\n"}
    out = snippet("dep-local", files=files, deps=["./pkg"],
                  code="import dep; print(dep.VALUE)")
    check("deps: a local tree is importable offline", out["stdout"], "7\n")
    out = runner.run(code="print(1)", deps=["./missing"])
    check("deps: a missing local tree is refused", out["status"], "refused")


def check_limits():
    out = snippet("limits", code="print(1)", memory_mb=100000,
                  timeout_s=100000, output_kb=100000)
    check("limits: huge values are clamped, not trusted",
          out["limits"].get("memory_mb"), runner.MAX_MEMORY_MB)
    check("limits: timeout is clamped",
          out["limits"].get("cpu_s"), int(runner.MAX_TIMEOUT_S) + 1)
    check("limits: output is clamped",
          len(out["stdout"]), 2)
    check_true("limits: the isolation is named",
               out["isolation"].get("engine") in ("bwrap", "unshare",
                                                  "rlimit"),
               out["isolation"])
    if shutil.which("bwrap"):
        check("limits: bubblewrap is the engine when installed",
              out["isolation"]["engine"], "bwrap")
        check("limits: pids are namespaced",
              out["isolation"]["pids"], "namespace")
    if shutil.which("prlimit"):
        check("limits: kernel limits are enforced",
              out["limits"].get("enforced"), True)


# --- runtimes and test runners ----------------------------------------------

SAMPLES = {
    "python": ("print(42)", {}),
    "bash": ("echo 42", {}),
    "sh": ("echo 42", {}),
    "node": ("console.log(42)", {"memory_mb": 2048}),
    "bun": ("console.log(42)", {}),
    "ruby": ("puts 42", {}),
    "perl": ('print "42\\n";', {}),
    "lua": ("print(42)", {}),
    "php": ('<?php echo 42, "\\n";', {}),
    "typescript": ("const x: number = 42; console.log(x);",
                   {"memory_mb": 2048}),
    "go": ('package main\nimport "fmt"\n'
           'func main() { fmt.Println(42) }\n', {"memory_mb": 1024}),
    "rust": ('fn main() { println!("42"); }\n', {"memory_mb": 2048}),
    "c": ('#include <stdio.h>\n'
          'int main(void) { puts("42"); return 0; }\n', {}),
    "cpp": ('#include <iostream>\n'
            'int main() { std::cout << "42\\n"; }\n', {}),
    "java": ('public class Main { public static void main(String[] a) '
             '{ System.out.println(42); } }\n', {"memory_mb": 2048}),
    "sql": ("select 42;\n", {}),
}


def check_runtimes():
    info = runner.runtime_info()
    check("runtime: every snippet language is reported",
          sorted(info), sorted(set(runner.LANGUAGES) - {"command"}))
    check("runtime: python is available", info["python"]["available"], True)
    for language in runner.LANGUAGES:
        if language == "command" or language not in SAMPLES:
            continue
        if not info[language]["available"]:
            print("  (%s absent: runtime check skipped)" % language)
            continue
        code, kwargs = SAMPLES[language]
        out = snippet(language, code=code, language=language, timeout_s=30,
                      **kwargs)
        check("%s: runs a trivial snippet" % language, out["status"], "done")
        check("%s: prints 42" % language, out["stdout"].strip(), "42")


def check_test_runners():
    cases = [("unittest",
              {"test_x.py": "import unittest\n"
                            "class T(unittest.TestCase):\n"
                            "    def test_ok(self): self.assertEqual(1 + 1, 2)\n"},
              [sys.executable, "-m", "unittest", "-q", "test_x"], {}, 512,
              None)]
    pytest = shutil.which("pytest")
    if pytest:
        cases.append(("pytest",
                      {"test_x.py": "def test_ok():\n    assert 1 + 1 == 2\n"},
                      [pytest, "-q"], {}, 512, None))
    node = shutil.which("node")
    if node:
        cases.append(("node-test",
                      {"x.test.js": 'const test = require("node:test");\n'
                                    'const a = require("node:assert");\n'
                                    'test("ok", () => a.equal(1 + 1, 2));\n'},
                      [node, "--test", "x.test.js"], {}, 2048, None))
    go = shutil.which("go")
    if go:
        cases.append(("go-test",
                      {"go.mod": "module x\n\ngo 1.22\n",
                       "x_test.go": 'package x\nimport "testing"\n'
                                    'func TestOK(t *testing.T) '
                                    '{ if 1+1 != 2 { t.Fail() } }\n'},
                      [go, "test", "./..."], {"GO111MODULE": "on"}, 1024,
                      None))
    cargo = shutil.which("cargo")
    if cargo:
        cases.append(("cargo-test",
                      {"Cargo.toml": '[package]\nname = "x"\n'
                                     'version = "0.1.0"\nedition = "2021"\n',
                       "src/lib.rs": "#[test]\nfn ok() { assert_eq!(1 + 1, 2); }\n"},
                      [cargo, "test", "-q"],
                      {"CARGO_NET_OFFLINE": "true"}, 2048, None))
    bash = shutil.which("bash")
    if bash:
        cases.append(("shell-test",
                      {"x.sh": "#!/bin/bash\nset -e\ntest 1 -eq 1\n"},
                      [bash, "x.sh"], {}, 512, None))
    sqlite = shutil.which("sqlite3")
    if sqlite:
        cases.append(("sql-test",
                      {"x.sql": "create table t(x);\n"
                                "insert into t values (42);\n"
                                "select x from t;\n"},
                      [sqlite, "-bail", ":memory:"], {}, 512,
                      ".read x.sql\n"))
    for name, files, command, env, memory_mb, stdin in cases:
        out = snippet(name, language="command", command=command, files=files,
                      env=env, memory_mb=memory_mb, stdin=stdin,
                      timeout_s=60)
        check("%s: the test command exits 0" % name, out["status"], "done")
    for name, exe, flag in (("javac", shutil.which("javac"), "-version"),
                           ("java", shutil.which("java"), "-version")):
        if not exe:
            continue
        out = snippet(name + "-version", language="command",
                      command=[exe, flag], memory_mb=2048)
        check("%s: a direct JVM command exits 0" % name, out["status"],
              "done")
        check_true("%s: bounded JVM options were applied" % name,
                   bool(out["limits"].get("jvm_opts")), out["limits"])


def check_policy():
    old = os.environ.get("REBAR_RUN_SANDBOX")
    try:
        os.environ["REBAR_RUN_SANDBOX"] = "bogus"
        out = snippet("bad-mode", code="print(1)")
        check("policy: an unknown sandbox mode is refused",
              out["status"], "refused")
        check("policy: the refusal names the mode", out["reason"],
              "bad-sandbox-mode")
        os.environ["REBAR_RUN_SANDBOX"] = "unshare"
        out = snippet("unshare-network", code="print(1)", network=True)
        check("policy: an explicit engine that cannot satisfy the request "
              "is refused", out["status"], "refused")
        check("policy: the refusal names the sandbox", out["reason"],
              "sandbox-unavailable")
        os.environ["REBAR_RUN_SANDBOX"] = "rlimit"
        out = snippet("rlimit", code="print(1)")
        check("policy: rlimit does not claim network isolation",
              out["isolation"].get("network"), "unavailable")
    finally:
        if old is None:
            os.environ.pop("REBAR_RUN_SANDBOX", None)
        else:
            os.environ["REBAR_RUN_SANDBOX"] = old


def check_prefixes():
    base = "/var/tmp"
    if not os.path.isdir(base) or not os.access(base, os.W_OK):
        print("  (/var/tmp is not writable: prefix mount check skipped)")
        return
    prefix = tempfile.mkdtemp(prefix="runner-prefix-", dir=base)
    try:
        os.makedirs(os.path.join(prefix, "bin"))
        os.makedirs(os.path.join(prefix, "lib"))
        tool = os.path.join(prefix, "bin", "tool")
        with open(tool, "w", encoding="utf-8") as fh:
            fh.write("#!/bin/sh\n")
        os.chmod(tool, 0o755)
        args = runner._mount_prefixes([tool], "command")
        pairs = list(zip(args, args[1:]))
        check_true("prefix: the executable's install root is mounted",
                   ("--ro-bind", prefix) in pairs, args)
        check_true("prefix: the home directory is not mounted",
                   ("--ro-bind", os.path.realpath(os.path.expanduser("~")))
                   not in pairs, args)
    finally:
        shutil.rmtree(prefix, ignore_errors=True)


def check_command_edges():
    out = runner.run(language="command", command=["/nonexistent/runner-edge"])
    check("command: a missing executable is refused, not raised",
          out["status"], "refused")
    check("command: the refusal names the launch", out["reason"],
          "exec-failed")
    out = runner.run(code="console.log(42)", language="javascript",
                     memory_mb=2048)
    check("command: a language alias resolves", out["language"], "node")
    check("command: the alias actually runs", out["stdout"], "42\n")
    out = runner.run(code="print(1)", deps=["--index-url=http://127.0.0.1:1"])
    check("command: a pip option is not accepted as a dependency",
          out["status"], "refused")
    check("command: the dependency refusal names the reason",
          out["reason"], "bad-dependency")
    out = runner.run(code="fn main( {", language="rust", memory_mb=2048)
    check("command: a compile failure is an error", out["status"], "error")
    check("command: the failing phase is named", out["phase"], "compile")


# --- cleanup and concurrency ------------------------------------------------

def check_cleanup():
    root = tempfile.mkdtemp(prefix="runner-clean-")
    try:
        runner.run(code="print(1)", workspace_root=root)
        check("cleanup: the workspace is removed", os.listdir(root), [])
        out = runner.run(code="print(1)", workspace_root=root,
                         keep_workspace=True)
        check("cleanup: keep_workspace leaves it to read", out["status"],
              "done")
        check_true("cleanup: the kept workspace exists",
                   os.path.isdir(out["workspace"]), out["workspace"])
    finally:
        shutil.rmtree(root, ignore_errors=True)


def check_concurrency():
    old = runner._SLOTS
    runner._SLOTS = threading.BoundedSemaphore(2)
    try:
        started = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            results = list(pool.map(
                lambda _: runner.run(code="import time; time.sleep(0.5)"),
                range(4)))
        elapsed = time.monotonic() - started
        check("concurrency: every job ran",
              [r["status"] for r in results], ["done"] * 4)
        check_true("concurrency: at most two ran at once",
                   1.0 <= elapsed < 1.8, "%.2fs" % elapsed)
    finally:
        runner._SLOTS = old


def main():
    check_languages()
    check_timeout()
    check_output_caps()
    check_memory()
    check_fork_bomb()
    check_filesystem()
    check_network()
    check_stdin()
    check_signals()
    check_shell()
    check_malformed()
    check_env()
    check_deps()
    check_limits()
    check_runtimes()
    check_test_runners()
    check_policy()
    check_prefixes()
    check_command_edges()
    check_cleanup()
    check_concurrency()
    total = len(PASS) + len(FAIL)
    print("RUNNER-DONE %d/%d" % (len(PASS), total))
    if FAIL:
        print("failed: " + ", ".join(FAIL[:10]))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
