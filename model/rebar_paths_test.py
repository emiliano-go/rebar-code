"""Seam selection: REBAR_HOME > vendor/rebar > sibling, and the pin gate.

The resolver is the one place that decides which checkout the branch runs
against, so this suite makes its order and its refusal reasons executable on
throwaway git repositories rather than on the machine's real checkouts:

  1. the first candidate that is a checkout with the core modules and the pin
     wins, and every loser carries its reason;
  2. a missing checkout, an uninitialized submodule, a checkout without the
     core modules, and a HEAD that is not the pin are each skipped with the
     reason that names them;
  3. a sibling ahead of the pin is accepted with the drift recorded, and
     REBAR_ALLOW_PIN_DRIFT keeps any other checkout;
  4. the gitlink reader takes mode 160000 only.

Nothing here needs torch, a model or the real submodule.

Run: python3 model/rebar_paths_test.py
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import rebar_paths  # noqa: E402

FAILS = []
TOTAL = [0]


def gate(name, ok, detail=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, detail))
    TOTAL[0] += 1
    if not ok:
        FAILS.append(name)


def _run(args, cwd=None):
    done = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError("%s failed: %s" % (args, done.stderr[-400:]))
    return done.stdout


def _init_repo(path):
    os.makedirs(path, exist_ok=True)
    _run(["git", "init", "-q", "-b", "main"], cwd=path)
    _run(["git", "config", "user.email", "test@example.com"], cwd=path)
    _run(["git", "config", "user.name", "test"], cwd=path)


def checkout(parent, name, modules=rebar_paths.REQUIRED_MODULES):
    """A throwaway base checkout with the core modules committed."""
    path = os.path.join(parent, name)
    _init_repo(path)
    os.makedirs(os.path.join(path, "model"), exist_ok=True)
    for module in modules:
        with open(os.path.join(path, "model", module), "w",
                  encoding="utf-8") as fh:
            fh.write("# %s\n" % module)
    _run(["git", "add", "-A"], cwd=path)
    _run(["git", "commit", "-qm", "base"], cwd=path)
    return path, rebar_paths.head(path)


def advance(path):
    """One more commit, so the checkout is ahead of the pin."""
    with open(os.path.join(path, "model", "extra.py"), "w",
              encoding="utf-8") as fh:
        fh.write("# ahead\n")
    _run(["git", "add", "-A"], cwd=path)
    _run(["git", "commit", "-qm", "ahead"], cwd=path)
    return rebar_paths.head(path)


def test_order(tmp):
    home, pin = checkout(tmp, "home")
    # Clones, so all three are the SAME commit: the order is what is under
    # test here, not three independently dated commits.
    sub = os.path.join(tmp, "sub")
    sib = os.path.join(tmp, "sib")
    _run(["git", "clone", "-q", home, sub])
    _run(["git", "clone", "-q", home, sib])

    got = rebar_paths.resolve(
        [("REBAR_HOME", home), ("submodule", sub), ("sibling", sib)], pin)
    gate("REBAR_HOME wins when it is usable", got["source"] == "REBAR_HOME",
         got["source"])
    gate("a winner at the pin reports ok", got["pin"]["ok"], got["pin"])
    gate("nothing is skipped when the first candidate wins",
         got["skipped"] == [], got["skipped"])

    got = rebar_paths.resolve(
        [("REBAR_HOME", ""), ("submodule", sub), ("sibling", sib)], pin)
    gate("an unset REBAR_HOME falls to the submodule",
         got["source"] == "submodule", got["source"])
    gate("the unset variable is skipped by name",
         any("REBAR_HOME" in reason and "no such checkout" in reason
             for reason in got["skipped"]), got["skipped"])

    empty = os.path.join(tmp, "empty")
    os.makedirs(empty)
    got = rebar_paths.resolve(
        [("submodule", empty), ("sibling", sib)], pin)
    gate("an empty submodule is skipped, the sibling wins",
         got["source"] == "sibling", got["source"])
    gate("an empty checkout names git submodule update --init",
         any("not initialized" in reason for reason in got["skipped"]),
         got["skipped"])


def test_skips(tmp):
    pin = "a" * 40
    thin, _ = checkout(tmp, "thin", modules=("copyfix2.py",))
    other, _ = checkout(tmp, "other")
    got = rebar_paths.resolve(
        [("submodule", thin), ("sibling", other)], pin)
    gate("a checkout without the core modules is skipped",
         any("missing" in reason and "v7.py" in reason
             for reason in got["skipped"]), got["skipped"])
    gate("a drifted checkout is skipped",
         any("!= BASE_PIN" in reason for reason in got["skipped"]),
         got["skipped"])
    gate("nothing usable answers path None", got["path"] is None, got["path"])
    gate("nothing usable says so on the pin",
         got["pin"]["reason"] == "no usable checkout", got["pin"])


def test_sibling_ahead(tmp):
    sib, pin = checkout(tmp, "ahead")
    new = advance(sib)
    got = rebar_paths.resolve([("sibling", sib)], pin)
    gate("a sibling ahead of the pin is accepted",
         got["path"] == os.path.abspath(sib), got["path"])
    gate("the accepted drift is recorded, not hidden",
         got["pin"]["ok"] is False
         and "ancestor" in got["pin"]["reason"], got["pin"])

    got = rebar_paths.resolve([("submodule", sib)], pin)
    gate("the same checkout as a submodule is refused",
         got["path"] is None, got["path"])
    gate("the refusal quotes both SHAs",
         any(pin in reason and new in reason for reason in got["skipped"]),
         got["skipped"])

    got = rebar_paths.resolve([("submodule", sib)], pin, allow_drift=True)
    gate("REBAR_ALLOW_PIN_DRIFT keeps it", got["path"] is not None
         and "REBAR_ALLOW_PIN_DRIFT" in got["pin"]["reason"], got["pin"])


def test_no_pin(tmp):
    path, _ = checkout(tmp, "unpinned")
    got = rebar_paths.resolve([("submodule", path)], "")
    gate("an empty pin still resolves the checkout", got["path"] is not None)
    gate("an empty pin says HEAD was not checked",
         "BASE_PIN is empty" in got["pin"]["reason"], got["pin"])


def test_base_pin_reader(tmp):
    path = os.path.join(tmp, "BASE_PIN")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# why it is pinned\n\n  ABCDEF0123  \n")
    gate("BASE_PIN reads the first non-comment token, normalized",
         rebar_paths.read_base_pin(path) == "abcdef0123",
         rebar_paths.read_base_pin(path))
    gate("a missing BASE_PIN answers the empty string",
         rebar_paths.read_base_pin(os.path.join(tmp, "nope")) == "")


def test_gitlink(tmp):
    repo = os.path.join(tmp, "super")
    _init_repo(repo)
    sha = "b" * 40
    _run(["git", "update-index", "--add", "--cacheinfo",
          "160000", sha, "vendor/rebar"], cwd=repo)
    gate("a mode 160000 entry is read as the gitlink",
         rebar_paths.gitlink_sha(repo) == sha, rebar_paths.gitlink_sha(repo))
    _run(["git", "update-index", "--add", "--cacheinfo",
          "100644", "c" * 40, "ordinary.txt"], cwd=repo)
    gate("an ordinary blob is not a gitlink",
         rebar_paths.gitlink_sha(repo, "ordinary.txt") == "")
    gate("an absent path is not a gitlink",
         rebar_paths.gitlink_sha(repo, "absent") == "")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        # One tree is enough: every test uses its own directory names.
        for test in (test_order, test_skips, test_sibling_ahead,
                     test_no_pin, test_base_pin_reader, test_gitlink):
            test(tmp)
    print("REBAR-PATHS-DONE %d/%d" % (TOTAL[0] - len(FAILS), TOTAL[0]))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
