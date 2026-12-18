"""Where the files are: one resolver, so no module names one machine.

The base checkout, the checkpoint directory and the base tool sources all
answer here, in one order each:

    REBAR_HOME              a base checkout; default the pinned ``vendor/rebar``
                            submodule, then a sibling ``../rebar``
    REBAR_MODEL_DIR         checkpoints; default ``/data/ornith-byte``
    REBAR_DATA_ROOT         an older name for ``REBAR_MODEL_DIR``
    REBAR_ALLOW_PIN_DRIFT   ``1`` keeps a checkout whose HEAD is not the pin

``model/BASE_PIN`` is the one base commit this branch is measured against, as
a full SHA. A candidate whose HEAD disagrees is skipped with the reason kept
in ``REBAR_SKIPPED``; a sibling checkout that is *ahead* of the pin is accepted
(a developer working on both repositories keeps it ahead), and
``REBAR_ALLOW_PIN_DRIFT=1`` accepts any HEAD for a deliberate A/B run while
still recording the drift. ``REBAR_SOURCE`` names the checkout that won and
``REBAR_PIN`` reports its HEAD against the pin.

Nothing here imports torch, so ``codegen/setup.py`` runs this on a bare
interpreter. ``model/core.py`` is the only module that imports the base.
"""

import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASE_PIN_PATH = os.path.join(ROOT, "model", "BASE_PIN")
GIT_TIMEOUT = 10  # seconds; a hung git must not hang every import

# Modules the branch imports through the seam. Both base layouts count:
# ``model/`` after the 08/12 restructure and the flat root before it.
REQUIRED_MODULES = ("copyfix2.py", "v5.py", "v6.py", "v7.py", "rebarloop.py")

# Tool sources the code tools reuse. They live in the base's ``tool_system/``
# today; the other locations keep the seam working if the base moves them out.
BASE_TOOLS = ("rebar_code", "skeleton", "codegate")
TOOL_LOCATIONS = (os.path.join("tool_system", "%s.py"),
                  os.path.join("tools", "%s.py"),
                  "%s.py",
                  os.path.join("rebar-mcp", "tool_system", "%s.py"))

MODEL_DIR_ENVS = ("REBAR_MODEL_DIR", "REBAR_DATA_ROOT")
DEFAULT_DATA_ROOT = "/data/ornith-byte"
DEFAULT_CHECKPOINT = "rebar8_v7.pt"
CHECKPOINTS = ("rebar8_v7.pt", "rebar8_v6_clean.pt",
               "rebar8_copygate2.pt", "rebar8_copygate.pt")


def _norm_sha(value):
    """A SHA as git prints it: lowercase, without surrounding whitespace."""
    return (value or "").strip().lower()


def read_base_pin(path=BASE_PIN_PATH):
    """The pinned base commit, read from ``model/BASE_PIN``.

    One full SHA on the first non-comment line; ``#`` starts a comment so the
    file can say why it is pinned. An unreadable file answers "" and every
    candidate then reports that it could not be checked, rather than being
    accepted silently.
    """
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.split("#", 1)[0].strip()
                if line:
                    return _norm_sha(line.split()[0])
    except OSError:
        pass
    return ""


BASE_PIN = read_base_pin()


def _git(path, *args):
    """Run git in ``path``, bounded and never raising.

    A missing git, a timeout and a directory that is not a repository all
    come back as a failure tuple, so a candidate is skipped with its reason
    instead of killing the import.
    """
    try:
        done = subprocess.run(("git", "-C", path) + args, capture_output=True,
                              text=True, timeout=GIT_TIMEOUT)
        return done.returncode, (done.stdout or "").strip()
    except (OSError, subprocess.SubprocessError):
        return 1, ""


def head(path):
    """The checkout's HEAD commit, or "" when it has none (or no git)."""
    if not path or not os.path.isdir(path):
        return ""
    rc, out = _git(path, "rev-parse", "HEAD")
    return _norm_sha(out) if rc == 0 else ""


def is_ancestor(path, older, newer):
    """Whether ``older`` is an ancestor of ``newer`` in that checkout."""
    rc, _ = _git(path, "merge-base", "--is-ancestor", older, newer)
    return rc == 0


def missing_modules(path):
    """Required base modules this checkout lacks, by filename."""
    return [name for name in REQUIRED_MODULES
            if not (os.path.isfile(os.path.join(path, "model", name))
                    or os.path.isfile(os.path.join(path, name)))]


def resolve(candidates, pin, allow_drift=False):
    """Pick the first usable base checkout and say why the others lost.

    ``candidates`` is ``[(label, path)]`` in priority order, ``pin`` the
    expected SHA. Returns ``{"path", "source", "skipped", "pin"}``: ``path``
    is None when nothing was usable, and ``pin`` reports the winner's ``head``
    against the ``expected`` pin (``ok``, ``source``, ``reason``).

    A candidate is skipped with a precise reason rather than used blindly.
    The sibling is the one exception to exact pinning: a developer working on
    both repositories keeps it ahead, so a pin that is an ancestor of its HEAD
    is accepted. ``allow_drift`` accepts any HEAD for a deliberate A/B
    measurement and still records the drift.
    """
    pin = _norm_sha(pin)
    skipped = []
    chosen = None
    for label, path in candidates:
        if not path or not os.path.isdir(path):
            skipped.append("%s (%s): no such checkout" % (label, path))
            continue
        if not os.listdir(path):
            skipped.append("%s (%s): not initialized; git submodule update "
                           "--init" % (label, path))
            continue
        missing = missing_modules(path)
        if missing:
            skipped.append("%s (%s): missing %s"
                           % (label, path, ", ".join(missing)))
            continue
        found = head(path)
        if not pin:
            chosen = (label, path, {
                "head": found, "expected": "", "ok": False, "source": label,
                "reason": "BASE_PIN is empty; HEAD was not checked"})
            break
        if found != pin:
            reason = "HEAD %s != BASE_PIN %s" % (found or "(none)", pin)
            ahead = (label == "sibling" and bool(found)
                     and is_ancestor(path, pin, found))
            if not (allow_drift or ahead):
                skipped.append("%s (%s): %s" % (label, path, reason))
                continue
            reason += (" (BASE_PIN is an ancestor; the sibling is ahead)"
                       if ahead else " (allowed by REBAR_ALLOW_PIN_DRIFT)")
            chosen = (label, path, {
                "head": found, "expected": pin, "ok": False, "source": label,
                "reason": reason})
            break
        chosen = (label, path, {
            "head": found, "expected": pin, "ok": True, "source": label,
            "reason": ""})
        break
    if chosen is None:
        return {"path": None, "source": None, "skipped": skipped,
                "pin": {"head": "", "expected": pin, "ok": False,
                        "source": None, "reason": "no usable checkout"}}
    label, path, report = chosen
    return {"path": os.path.abspath(path), "source": label,
            "skipped": skipped, "pin": report}


def gitlink_sha(root=ROOT, path="vendor/rebar"):
    """The gitlink SHA the superproject records for ``path``, or "".

    A submodule entry is mode 160000; anything else at that path is not a
    gitlink and is reported as absent rather than misread as one.
    """
    rc, out = _git(root, "ls-files", "-s", "--", path)
    fields = out.split()
    if rc != 0 or len(fields) < 2 or fields[0] != "160000":
        return ""
    return _norm_sha(fields[1])


def candidates():
    """The base checkouts to try, most specific first."""
    return [
        ("REBAR_HOME", os.environ.get("REBAR_HOME")),
        ("submodule", os.path.join(ROOT, "vendor", "rebar")),
        ("sibling", os.path.join(ROOT, os.pardir, "rebar")),
    ]


def allow_drift():
    """Whether a deliberate run against another base commit was asked for."""
    return os.environ.get("REBAR_ALLOW_PIN_DRIFT") == "1"


def resolved():
    """The resolver's answer, with the gitlink disagreement folded in.

    The gitlink is the pin the superproject records, so a disagreement with
    ``BASE_PIN`` means the file and the index say different things. It is
    reported on the pin rather than raised: the checkout can still be the
    right one, and the mismatch is exactly what a reader needs to see.
    """
    out = resolve(candidates(), BASE_PIN, allow_drift=allow_drift())
    link = gitlink_sha()
    out["gitlink"] = link
    if link and BASE_PIN and link != BASE_PIN:
        out["pin"]["reason"] = "; ".join(
            part for part in (out["pin"]["reason"],
                              "gitlink %s != BASE_PIN %s" % (link, BASE_PIN))
            if part)
    return out


def base_tool(name):
    """The path of a tool source in the resolved base, or "".

    The base owns these modules; the branch imports the checkout's copy so a
    pin move changes the tools with it. Several locations are searched because
    the base has been moving its tool layer (`tool_system/` today, a separate
    ``rebar-mcp`` tree in some revisions), and a missing tool is answered as
    missing rather than guessed at.
    """
    base = resolved()["path"]
    if not base:
        return ""
    for template in TOOL_LOCATIONS:
        path = os.path.join(base, template % name)
        if os.path.isfile(path):
            return path
    return ""


def data_root():
    """The directory checkpoints and corpora are read from.

    ``REBAR_MODEL_DIR`` first, then its older name ``REBAR_DATA_ROOT``, then
    the historical default. Data lives outside the repository by design, so
    unlike the base checkout there is no in-repo fallback to silently use.
    """
    for name in MODEL_DIR_ENVS:
        value = os.environ.get(name)
        if value:
            return os.path.abspath(os.path.expanduser(value))
    return DEFAULT_DATA_ROOT


def model_dirs():
    """Every directory a checkpoint may live in, most specific first."""
    return [data_root()]


def model_dir():
    """The directory the model is read from: the first that exists."""
    return next((d for d in model_dirs() if os.path.isdir(d)),
                model_dirs()[-1])


def ckpt(name=DEFAULT_CHECKPOINT):
    """The first directory holding ``name``, else where it would have to be."""
    for directory in model_dirs():
        path = os.path.join(directory, name)
        if os.path.exists(path):
            return path
    return os.path.join(model_dir(), name)


def present():
    """Which known checkpoints exist, by name."""
    return {name: any(os.path.exists(os.path.join(directory, name))
                      for directory in model_dirs())
            for name in CHECKPOINTS}


def report():
    """What is installed, and where, as a dictionary.

    The keys are the questions a person asks before a failure: which base
    checkout is in use and is it the pin, where are the checkpoints, and
    which base tool sources can the code tools import.
    """
    got = resolved()
    pin = got["pin"]
    out = {
        "base": got["path"],
        "source": got["source"],
        "skipped": got["skipped"],
        "pin": pin,
        "base_pin": BASE_PIN,
        "gitlink": got["gitlink"],
        "checkout_head": head(got["path"]),
        "allow_pin_drift": allow_drift(),
        "data_root": data_root(),
        "model_dirs": model_dirs(),
        "checkpoints": present(),
        "default_checkpoint": ckpt(),
        "tools": {name: base_tool(name) for name in BASE_TOOLS},
    }
    out["ready"] = bool(got["path"]) and (
        bool(pin.get("ok")) or allow_drift() or not BASE_PIN)
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(report(), indent=2, sort_keys=True))
