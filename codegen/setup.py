"""Check, and optionally exercise, everything the code tools need.

A clone carries the code, not the base: ``vendor/rebar`` is a submodule, so it
needs ``git submodule update --init`` once. Checkpoints and corpora live
outside the repository (``REBAR_MODEL_DIR``, default ``/data/ornith-byte/``),
and torch is only needed when a tool actually fills code with the model.

    python3 codegen/setup.py            report; exit 1 if a required piece is missing
    python3 codegen/setup.py --smoke    also round-trip every MCP tool over stdio,
                                       and discover shapes in this repository
    python3 codegen/setup.py --json     machine readable

``code_status``, ``code_review``, ``code_outline``, ``code_explain`` and
``code_scaffold`` need the base checkout and its tool sources; ``code_search``
and ``code_symbols`` need only the tree, ``code_git`` also the git binary, and
``code_generate``
fills with the model only when torch, a checkpoint and the retrieval index are
all present, and says which one is missing otherwise. Nothing here downloads
anything.
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "model"))

import rebar_paths  # noqa: E402
import proc  # noqa: E402

MIN_PYTHON = (3, 10)
LINT_ENGINES = ("ruff", "pyflakes", "pytest")


class Step(object):
    """One line of the checklist: what was asked, what was found, how to fix it."""

    def __init__(self, name, ok, detail, fix="", required=True):
        self.name = name
        self.ok = ok
        self.detail = detail
        self.fix = fix
        self.required = required

    def as_dict(self):
        return {"name": self.name, "ok": self.ok, "detail": self.detail,
                "fix": self.fix, "required": self.required}


def check_python():
    here = sys.version_info[:2]
    return Step("python", here >= MIN_PYTHON,
                "%s (%s)" % (sys.version.split()[0], sys.executable),
                "install Python %d.%d or newer" % MIN_PYTHON)


def check_base():
    report = rebar_paths.report()
    if not report["base"]:
        return Step("base checkout", False, "none usable",
                    "git submodule update --init --recursive, or set REBAR_HOME")
    return Step("base checkout", True, "%s (%s)" % (report["base"],
                                                    report["source"]))


def check_pin():
    report = rebar_paths.report()
    pin = report["pin"]
    if not report["base"]:
        return Step("base pin", False, "no checkout to check",
                    "git submodule update --init")
    if pin.get("ok"):
        return Step("base pin", True, "%s matches HEAD" % report["base_pin"])
    return Step("base pin", False, pin.get("reason") or "HEAD is not the pin",
                "git submodule update --init, or REBAR_ALLOW_PIN_DRIFT=1 for "
                "a deliberate A/B run")


def check_gitlink():
    report = rebar_paths.report()
    if not report["base_pin"]:
        return Step("gitlink", False, "model/BASE_PIN is empty",
                    "put the base commit in model/BASE_PIN")
    if report["gitlink"] == report["base_pin"]:
        return Step("gitlink", True, report["gitlink"])
    return Step("gitlink", False, "index has %s, BASE_PIN is %s"
                % (report["gitlink"] or "(none)", report["base_pin"]),
                "commit the vendor/rebar gitlink and model/BASE_PIN together")


def check_base_tools():
    report = rebar_paths.report()
    missing = [name for name, path in report["tools"].items() if not path]
    if not report["base"]:
        return Step("base tools", False, "no base checkout",
                    "git submodule update --init")
    return Step("base tools", "rebar_code" not in missing,
                "all present" if not missing else "missing " + ", ".join(missing),
                "the base checkout at %s does not ship them; move the pin"
                % report["base"],
                required="rebar_code" not in missing)


def check_torch():
    try:
        import torch  # noqa: F401
    except Exception as exc:  # ImportError, or a broken install
        return Step("torch", False, "%s: %s" % (type(exc).__name__, exc),
                    "only code_generate's model fills need it; install a CPU "
                    "torch for this interpreter", required=False)
    return Step("torch", True, torch.__version__, required=False)


def check_checkpoint():
    path = rebar_paths.ckpt()
    if os.path.exists(path):
        return Step("checkpoint", True, path, required=False)
    return Step("checkpoint", False, "missing at %s" % path,
                "set REBAR_MODEL_DIR to the directory that holds it",
                required=False)


def check_index():
    path = os.path.join(rebar_paths.data_root(), "plain", "fa-full")
    return Step("retrieval index", os.path.isdir(path),
                path if os.path.isdir(path) else "missing at %s" % path,
                "build it with training/codegen_corpus3.py, or pass index=",
                required=False)


def check_model_deps():
    """The modules the model-fill path imports beyond torch itself."""
    src = os.environ.get("BYTE_AGENT_SRC")
    if src and os.path.isdir(src) and src not in sys.path:
        sys.path.insert(0, src)
    missing = []
    try:
        import byte_agent  # noqa: F401
    except Exception:
        missing.append("byte_agent")
    try:
        import textshards  # noqa: F401
        reader = "textshards"
    except Exception:
        try:
            import plainshards  # noqa: F401
            reader = "plainshards"
        except Exception:
            reader = "none"
            missing.append("textshards/plainshards")
    if missing:
        return Step("model deps", False, "missing " + ", ".join(missing),
                    "only code_generate's model fills need them: set "
                    "BYTE_AGENT_SRC to the directory holding byte_agent; "
                    "model/plainshards.py reads the index without textshards",
                    required=False)
    return Step("model deps", True, "byte_agent, %s" % reader, required=False)


def check_lint():
    found = {name: _runs(name) for name in LINT_ENGINES}
    return Step("lint engines", any(found.values()),
                ", ".join("%s=%s" % (name, "yes" if there else "no")
                          for name, there in found.items()),
                "ruff/pyflakes sharpen code_review; pytest runs the suites",
                required=False)


def _runs(name):
    """Whether the named engine exists AND starts.

    A pyenv/mise shim can sit on PATH while the command it fronts is not
    installed for this interpreter, so ``shutil.which`` alone would report a
    linter that ``code_review`` cannot actually run. This interpreter's own
    bin/ is tried first, then PATH, and the first one that answers counts.
    """
    for exe in _candidates(name):
        try:
            done = proc.execute([exe, "--version"], 20)
        except OSError:
            continue
        if done["exit_code"] == 0:
            return True
    return False


def _candidates(name):
    """Executables a tool name may resolve to, this interpreter's first.

    A venv that was not activated keeps its bin/ off PATH, so
    ``.venv/bin/python codegen/setup.py`` would otherwise report the very
    linters installed in that venv as missing. PATH follows, so a tool from
    outside the venv still counts when the venv does not carry it.
    """
    import shutil
    out = []
    for found in (os.path.join(os.path.dirname(sys.executable), name),
                  shutil.which(name)):
        if (found and found not in out and os.path.isfile(found)
                and os.access(found, os.X_OK)):
            out.append(found)
    return out


def check_venv():
    path = os.path.join(ROOT, ".venv", "bin", "python")
    return Step("checkout .venv", os.path.exists(path),
                path if os.path.exists(path) else "absent",
                "python3 -m venv .venv && .venv/bin/pip install torch "
                "numpy pyflakes ruff; codegen/serve prefers it when present",
                required=False)


def smoke_mcp():
    """Round-trip every MCP tool over stdio, by running the server suite."""
    started = time.time()
    done = proc.execute([sys.executable, os.path.join(HERE, "server_test.py")],
                        600, out_cap=1048576, err_cap=1048576, cwd=ROOT)
    last = (done["stdout"] or "").strip().splitlines()
    ok = done["exit_code"] == 0 and not done["timed_out"]
    return Step("MCP round trip", ok,
                (last[-1] if last else "(no output)")
                + (" (timed out)" if done["timed_out"] else "")
                + " in %.1f s" % (time.time() - started),
                "python3 codegen/server_test.py for the full output")


def smoke_shapes():
    """Discover shapes in this repository, which needs no model at all."""
    import shapegen
    shapes, skipped = shapegen.discover([os.path.join(ROOT, "codegen")])
    slots = sum(len(shapegen.slots_for(shape)) for shape in shapes[:20])
    return Step("shape discovery", bool(shapes),
                "%d shapes, %d slots in the first 20, %d unreadable files"
                % (len(shapes), slots, skipped),
                "codegen/shapegen.py --root ." if not shapes else "")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true",
                    help="also round-trip the MCP tools and discover shapes")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    steps = [check_python(), check_base(), check_pin(), check_gitlink(),
             check_base_tools(), check_torch(), check_checkpoint(),
             check_index(), check_model_deps(), check_lint(), check_venv()]
    if args.smoke:
        steps.append(smoke_mcp())
        steps.append(smoke_shapes())

    failed = [step for step in steps if not step.ok and step.required]
    if args.json:
        print(json.dumps({"steps": [step.as_dict() for step in steps],
                          "ready": not failed}, indent=2))
        return 1 if failed else 0

    width = max(len(step.name) for step in steps)
    for step in steps:
        print("%-*s  %-8s %s" % (width, step.name,
                                 "ok" if step.ok else
                                 ("missing" if step.required else "optional"),
                                 step.detail))
        if not step.ok and step.fix:
            print("%-*s  %-8s fix: %s" % (width, "", "", step.fix))
    print()
    if failed:
        print("not ready: %s" % ", ".join(step.name for step in failed))
        return 1
    print("ready: the base checkout is at the pin and the code tools can run")
    return 0


if __name__ == "__main__":
    sys.exit(main())
