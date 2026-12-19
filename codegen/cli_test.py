"""The command line contract: exit codes, JSON, git modes and the hook.

The CLI is the integration surface every other adapter stands on, so this
suite checks the parts a hook or a CI job reads rather than the prose:

  1. ``--help`` and ``status`` answer, and ``status`` gates on readiness;
  2. ``review`` exits 1 on a finding, 0 on a clean file and 3 on a miss,
     with ``--json`` carrying the same fields as the MCP payload;
  3. ``--staged``/``--staged-diff``/``--diff``/``--changed`` read the index
     and the diff, not the working tree by accident;
  4. ``run`` propagates the sandboxed command's exit code and refuses a bad
     language instead of pretending it ran;
  5. the pre-commit hook blocks a finding, fails open on a missing
     checkout, and fails closed when REBAR_CODE_REQUIRE=1.

Run: python3 codegen/cli_test.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CLI = os.path.join(HERE, "cli.py")

FAILS = []
TOTAL = [0]

BAD = "import os\n\n\ndef f(a=[]):\n    return a\n"
GOOD = "def add(a, b):\n    return a + b\n"


def gate(name, ok, detail=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, detail))
    TOTAL[0] += 1
    if not ok:
        FAILS.append(name)


def rc(*argv, cwd=None, env=None, timeout=180):
    """One CLI call, as a hook would make it."""
    full = dict(os.environ)
    full.update(env or {})
    return subprocess.run([sys.executable, CLI] + list(argv),
                          cwd=cwd or ROOT, env=full, capture_output=True,
                          text=True, timeout=timeout)


def as_json(done):
    try:
        return json.loads(done.stdout)
    except ValueError:
        return None


def base_ready():
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.join(ROOT, "model"))
    import rebar_paths
    return bool(rebar_paths.report()["base"])


def write(path, text):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def test_help():
    done = rc("--help")
    gate("help exits 0", done.returncode == 0, done.returncode)
    gate("help lists review", "review" in done.stdout)
    done = rc()
    gate("no subcommand is a usage error", done.returncode == 2, done.returncode)


def test_status():
    done = rc("status", "--json")
    payload = as_json(done)
    gate("status is JSON", isinstance(payload, dict))
    if not isinstance(payload, dict):
        return
    gate("status has a pin", "pin" in payload)
    want = 0 if payload.get("ready") else 3
    gate("status exit follows readiness", done.returncode == want,
         "%s want %s" % (done.returncode, want))


def test_read_only(tmp):
    write(os.path.join(tmp, "good.py"), GOOD)
    write(os.path.join(tmp, "bad.py"), BAD)

    done = rc("outline", "good.py", "--root", tmp, "--json")
    payload = as_json(done)
    gate("outline exits 0", done.returncode == 0, done.stderr.strip()[-200:])
    gate("outline names the function",
         any(f.get("name") == "add" for f in (payload or {}).get("functions") or []))

    done = rc("explain", "bad.py", "--root", tmp, "--symbol", "f", "--json")
    payload = as_json(done)
    gate("explain exits 0", done.returncode == 0, done.stderr.strip()[-200:])
    gate("explain names the symbol",
         ((payload or {}).get("symbol") or {}).get("name") == "f")

    done = rc("review", "good.py", "--root", tmp, "--json")
    payload = as_json(done)
    gate("clean review exits 0", done.returncode == 0, done.returncode)
    gate("clean review is clean", (payload or {}).get("clean") is True)

    done = rc("review", "bad.py", "--root", tmp, "--json")
    payload = as_json(done)
    gate("finding review exits 1", done.returncode == 1, done.returncode)
    gate("finding review counts it",
         (payload or {}).get("total_findings", 0) >= 1)
    findings = (payload or {}).get("findings") or []
    gate("a finding carries file and line",
         bool(findings) and findings[0].get("file") and findings[0].get("line"))

    done = rc("review", "missing.py", "--root", tmp)
    gate("a missing target exits 3", done.returncode == 3, done.returncode)

    done = rc("generate", "bad.py", "--root", tmp, "--json")
    payload = as_json(done)
    gate("generate exits 0 without a model", done.returncode == 0,
         done.stderr.strip()[-200:])
    gate("generate discovers a shape", bool((payload or {}).get("shapes")))
    gate("generate says the model is na",
         ((payload or {}).get("model") or {}).get("status") == "na")
    done = rc("generate", "bad.py", "--root", tmp, "--require-model")
    gate("--require-model exits 3 without a fill", done.returncode == 3,
         done.returncode)


def test_run():
    done = rc("run", "--code", "print('hello')")
    gate("run exits 0", done.returncode == 0, done.returncode)
    gate("run captures stdout", "hello" in done.stdout, done.stdout.strip())

    done = rc("run", "--code", "import sys; sys.exit(7)")
    gate("run propagates a nonzero exit", done.returncode == 7,
         done.returncode)

    done = rc("run", "--language", "nope", "--code", "x")
    gate("an unknown language exits 2", done.returncode == 2, done.returncode)
    gate("an unknown language is named", "unknown-language" in done.stderr,
         done.stderr.strip()[-100:])


def git(repo, *argv, env=None):
    full = dict(os.environ)
    full.update(env or {})
    return subprocess.run(["git", "-C", repo] + list(argv), env=full,
                          capture_output=True, text=True, timeout=120)


def test_git_modes(tmp):
    repo = os.path.join(tmp, "repo")
    os.makedirs(repo)
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "test")
    git(repo, "reset", "-q")  # the blocked commits left their files staged
    write(os.path.join(repo, "good.py"), GOOD)
    git(repo, "add", "good.py")

    done = rc("review", "--staged", "--json", cwd=repo)
    payload = as_json(done)
    gate("staged clean exits 0", done.returncode == 0, done.returncode)
    gate("staged clean reviewed a file", len((payload or {}).get("files") or []) == 1)

    write(os.path.join(repo, "bad.py"), BAD)
    git(repo, "add", "bad.py")
    done = rc("review", "--staged", "--json", cwd=repo)
    payload = as_json(done)
    gate("staged finding exits 1", done.returncode == 1, done.returncode)
    gate("staged finding aggregates",
         (payload or {}).get("total_findings", 0) >= 1)
    gate("staged finding counts engines",
         bool((payload or {}).get("counts")))

    done = rc("review", "--staged-diff", cwd=repo)
    gate("staged diff runs", done.returncode in (0, 1), done.returncode)

    done = rc("review", "--diff", cwd=repo)
    gate("diff runs with no HEAD", done.returncode in (0, 1), done.returncode)

    done = rc("review", "--changed", cwd=repo)
    gate("changed runs with no HEAD", done.returncode in (0, 1), done.returncode)


def test_hook(tmp):
    repo = os.path.join(tmp, "hook-repo")
    os.makedirs(repo)
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "test")

    checkout = os.path.join(tmp, "checkout")
    write(os.path.join(checkout, "codegen", "rc"),
          "#!/usr/bin/env bash\nexec %s %s \"$@\"\n" % (sys.executable, CLI))
    os.chmod(os.path.join(checkout, "codegen", "rc"), 0o755)

    hooks = os.path.join(repo, ".git", "hooks")
    os.makedirs(hooks, exist_ok=True)
    # A user's global core.hooksPath would otherwise replace .git/hooks.
    git(repo, "config", "core.hooksPath", hooks)
    hook = os.path.join(hooks, "pre-commit")
    shutil.copy(os.path.join(HERE, "hooks", "pre-commit"), hook)
    os.chmod(hook, 0o755)

    write(os.path.join(repo, "bad.py"), BAD)
    git(repo, "add", "bad.py")
    done = git(repo, "commit", "-m", "bad", env={"REBAR_CODE_HOME": checkout})
    gate("hook blocks a finding", done.returncode != 0, done.returncode)
    count = git(repo, "rev-list", "--count", "HEAD")
    gate("a blocked commit made nothing", count.stdout.strip() in ("", "0"),
         count.stdout.strip())

    done = git(repo, "commit", "-m", "bad, no checkout",
               env={"REBAR_CODE_HOME": os.path.join(tmp, "absent")})
    gate("a missing checkout fails open", done.returncode == 0,
         done.returncode)

    write(os.path.join(repo, "bad2.py"), BAD)
    git(repo, "add", "bad2.py")
    done = git(repo, "commit", "-m", "bad, required",
               env={"REBAR_CODE_HOME": os.path.join(tmp, "absent"),
                    "REBAR_CODE_REQUIRE": "1"})
    gate("REBAR_CODE_REQUIRE=1 fails closed", done.returncode != 0,
         done.returncode)

    git(repo, "reset", "-q")  # the blocked commits left their files staged
    write(os.path.join(repo, "good.py"), GOOD)
    git(repo, "add", "good.py")
    done = git(repo, "commit", "-m", "good", env={"REBAR_CODE_HOME": checkout})
    gate("hook allows a clean commit", done.returncode == 0,
         done.stderr[-300:])


def main():
    test_help()
    test_status()
    test_run()
    with tempfile.TemporaryDirectory() as tmp:
        if base_ready():
            test_read_only(tmp)
            test_git_modes(tmp)
            test_hook(tmp)
        else:
            print("SKIP review/outline/generate/hook: no base checkout")
    print("CLI-DONE %d/%d" % (TOTAL[0] - len(FAILS), TOTAL[0]))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
