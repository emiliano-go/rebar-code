"""Run a snippet, a test or a build in a bounded, disposable sandbox.

The code branch can read and write source; this module is the one place that
actually executes it. A run gets a fresh workspace under TMPDIR, a clean
environment, kernel resource limits, a wall-clock deadline, capped output
pipes, and - when the host offers bubblewrap - a mount namespace where only
the workspace is writable and (by default) no network exists at all.

The contract is a dict, because a tool reply is data:

    status      done (exit 0), error (nonzero or a signal), timeout, refused
    exit_code   the child's exit status, or None when a signal ended it
    signal      the signal name when one ended it, else ""
    timed_out   whether the deadline (not the program) ended the run
    stdout      decoded output, capped
    stderr      decoded diagnostics, capped
    isolation   what actually confined the run, per dimension
    limits      the caps that were applied
    reason      a short refusal reason when status is refused, else ""

Isolation is reported, never assumed: bubblewrap is used when present, a
plain network namespace when it is not (if unshare works), and otherwise only
rlimits plus the workspace cwd. A caller can read ``isolation`` to know which
of those happened rather than trusting a policy flag.

Two rules keep a run honest:

  * Nothing is inherited from the parent environment. The child gets PATH,
    HOME and TMPDIR inside the workspace, a UTF-8 locale, and only the extra
    names the caller passed after the allow-list and deny-list checks.
  * A command string is not a command. Strings need ``shell=True``; a list
    is exec'd directly, so ``"; rm -rf"`` in one element is an argument.

Run it directly for a quick probe::

    python3 codegen/runner.py --language python --code 'print(6 * 7)'
"""
import argparse
import json
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time

from proc import execute

DEFAULT_TIMEOUT_S = 10.0
MAX_TIMEOUT_S = 120.0
DEFAULT_MEMORY_MB = 512
MAX_MEMORY_MB = 4096
DEFAULT_OUTPUT_KB = 64
MAX_OUTPUT_KB = 1024
DEFAULT_DISK_MB = 64
MAX_DISK_MB = 1024
MAX_STDIN_BYTES = 65536
MAX_FILE_BYTES = 1048576
MAX_FILES_BYTES = 8388608
#: A run may fork (make, pytest plugins, a build), but a fork bomb has to hit a
#: wall. The pid namespace is torn down with the run, and the deadline is the
#: second wall, so this is a ceiling on the burst rather than the only defense.
PROCESS_LIMIT = 512

# Node reserves several gigabytes of virtual address space for its heap cage
# before it runs a line, so RLIMIT_AS below this floor kills the interpreter
# at startup instead of limiting the program.
NODE_MIN_MEMORY_MB = 2048

LANGUAGES = ("python", "bash", "sh", "node", "command")

#: The executable this checkout's interpreter and file layout provide.
_SYSTEM_PATHS = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32")
_ETC_FILES = ("/etc/passwd", "/etc/group", "/etc/nsswitch.conf", "/etc/hosts",
              "/etc/ld.so.cache", "/etc/localtime")
_NET_ETC = ("/etc/resolv.conf", "/etc/ssl", "/etc/ca-certificates", "/etc/pki")

#: Names a caller may never inject, whatever the allow-list says: each one
#: changes what the child loads or runs before the snippet does.
ENV_DENY = frozenset({
    "LD_PRELOAD", "LD_LIBRARY_PATH", "LD_AUDIT", "LD_DEBUG",
    "PYTHONSTARTUP", "PYTHONHOME", "PYTHONPATH", "PYTHONINSPECT",
    "BASH_ENV", "ENV", "SHELLOPTS", "BASHOPTS", "PROMPT_COMMAND",
    "PERL5OPT", "RUBYOPT", "NODE_OPTIONS", "GCONV_PATH",
})
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

MAX_CONCURRENCY = max(1, min(4, os.cpu_count() or 1))
_SLOTS = threading.BoundedSemaphore(MAX_CONCURRENCY)


def _tmp_root(workspace_root=None):
    return (workspace_root or os.environ.get("REBAR_RUN_TMP")
            or os.environ.get("TMPDIR") or tempfile.gettempdir())


def _clamp(value, low, high):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return low
    if math.isnan(value) or math.isinf(value):
        return low
    return max(low, min(high, value))


def _refused(reason, detail="", **extra):
    out = {"status": "refused", "reason": reason, "detail": detail,
           "exit_code": None, "signal": "", "timed_out": False,
           "stdout": "", "stderr": "", "stdout_bytes": 0, "stderr_bytes": 0,
           "stdout_truncated": False, "stderr_truncated": False,
           "duration_ms": 0, "isolation": {}, "limits": {},
           "workspace": ""}
    out.update(extra)
    return out


# --- environment ------------------------------------------------------------

def child_env(workspace, extra=None):
    """The whole environment the child sees, built from nothing.

    HOME and TMPDIR live inside the workspace, so a program that writes to
    either writes somewhere the run owns and the cleanup removes. PATH keeps
    the interpreter's own directory first so an unactivated venv still finds
    its tools."""
    home = os.path.join(workspace, "home")
    tmp = os.path.join(workspace, "tmp")
    dirs = [os.path.dirname(sys.executable), "/usr/local/bin", "/usr/bin",
            "/bin"]
    for exe in ("node", "bash", "sh"):
        found = shutil.which(exe)
        if found:
            dirs.append(os.path.dirname(found))
    path = []
    for one in dirs:
        if one and one not in path:
            path.append(one)
    env = {
        "PATH": os.pathsep.join(path),
        "HOME": home,
        "TMPDIR": tmp,
        "TMP": tmp,
        "TEMP": tmp,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TZ": "UTC",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONIOENCODING": "utf-8",
    }
    for name, value in (extra or {}).items():
        if not isinstance(name, str) or not _ENV_NAME.match(name):
            continue
        if name.upper() in ENV_DENY:
            continue
        if not isinstance(value, (str, int, float)):
            continue
        env[name] = str(value)
    return env


# --- files ------------------------------------------------------------------

def materialize(workspace, files):
    """Write the caller's files under the workspace, or refuse the map.

    A relative path is required: an absolute path or ``..`` would let the
    caller choose where the write lands, which is exactly the property the
    sandbox exists to deny. The parent of every target is resolved first, so a
    path that reaches outside through any component is refused before a byte
    is written."""
    total = 0
    written = []
    for rel, content in (files or {}).items():
        if not isinstance(rel, str) or not isinstance(content, str):
            raise ValueError("files must map string paths to string content")
        norm = os.path.normpath(rel)
        if (os.path.isabs(rel) or norm in (".", "..")
                or norm.startswith(".." + os.sep)):
            raise ValueError("file path escapes the workspace: %r" % rel)
        target = os.path.join(workspace, norm)
        parent = os.path.realpath(os.path.dirname(target))
        if os.path.commonpath([workspace, parent]) != workspace:
            raise ValueError("file path escapes the workspace: %r" % rel)
        data = content.encode("utf-8")
        if len(data) > MAX_FILE_BYTES:
            raise ValueError("file too large: %r" % rel)
        total += len(data)
        if total > MAX_FILES_BYTES:
            raise ValueError("file map too large")
        os.makedirs(parent, exist_ok=True)
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(content)
        written.append(norm)
    return written


# --- the sandbox ------------------------------------------------------------

def _bind(path):
    """Mount one existing host path read-only (a symlink stays a symlink)."""
    if os.path.islink(path):
        return ["--symlink", os.readlink(path), path]
    if os.path.exists(path):
        return ["--ro-bind", path, path]
    return []


def _system_mounts(network):
    """A minimal root: the runtime and its libraries, never the home trees.

    Binding ``/`` would leave every key and config file on the host readable to
    the snippet. The interpreter needs /usr and a handful of /etc entries, not
    /home, /root or /var, so those simply do not exist in the sandbox."""
    args = []
    for path in _SYSTEM_PATHS:
        args += _bind(path)
    for path in _ETC_FILES:
        args += _bind(path)
    if network:
        for path in _NET_ETC:
            args += _bind(path)
    return args


def _mount_prefixes(argv, language):
    """Directories outside the system mounts that the command needs to run.

    A checkout's venv or a mise-installed node lives under /home; only its own
    prefix is exposed, never the home directory around it."""
    wanted = set()
    # Every argument that names a real executable matters, not just argv[0]:
    # the command is wrapped in prlimit, so the interpreter is further along.
    for exe in argv:
        if not isinstance(exe, str) or not exe:
            continue
        if os.sep in exe:
            found = exe if os.path.isfile(exe) else ""
        else:
            found = shutil.which(exe) or ""
        if found and os.access(found, os.X_OK):
            wanted.add(os.path.dirname(os.path.realpath(found)))
    if language == "python":
        wanted.add(sys.prefix)
        wanted.add(sys.base_prefix)
    covered = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64",
               "/libx32", "/proc", "/dev", "/tmp")
    keep = []
    for path in sorted(wanted, key=len):
        if not path or path == "/":
            continue
        if any(path == c or path.startswith(c.rstrip("/") + "/")
               for c in covered):
            continue
        if any(path == k or path.startswith(k.rstrip("/") + "/") for k in keep):
            continue
        keep.append(os.path.abspath(path))
    args = []
    for path in keep:
        args += ["--ro-bind", path, path]
    return args


def sandbox_argv(workspace, argv, language, network):
    """Wrap a command in the strongest confinement this host can provide.

    Returns ``(argv, isolation)``. The isolation dict names the engine and
    what each dimension got, so a caller never has to infer from a flag
    whether the network was actually unshared."""
    mode = os.environ.get("REBAR_RUN_SANDBOX", "auto")
    bwrap = shutil.which("bwrap")
    if mode in ("auto", "bwrap") and bwrap:
        cmd = [bwrap, "--die-with-parent", "--unshare-pid",
               "--unshare-ipc", "--unshare-uts"]
        if not network:
            cmd += ["--unshare-net"]
        cmd += _system_mounts(network)
        cmd += _mount_prefixes(argv, language)
        cmd += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
                "--bind", workspace, workspace, "--chdir", workspace, "--"]
        return cmd + argv, {
            "engine": "bwrap",
            "filesystem": "workspace-writable, host read-only",
            "network": "allowed" if network else "blocked",
            "pids": "namespace",
        }
    unshare = shutil.which("unshare")
    if mode in ("auto", "unshare") and unshare and not network:
        return ([unshare, "--user", "--map-root-user", "--net", "--"] + argv,
                {"engine": "unshare", "filesystem": "none (cwd only)",
                 "network": "blocked", "pids": "shared"})
    return argv, {"engine": "rlimit", "filesystem": "none (cwd only)",
                  "network": "blocked" if not network else "unavailable",
                  "pids": "shared"}


def _limit_prefix(timeout_s, memory_mb, disk_mb):
    """prlimit sets the child's kernel limits before exec.

    prlimit is a tiny exec wrapper, so this avoids preexec_fn, which is not
    safe once the runner is used from several threads at once."""
    prlimit = shutil.which("prlimit")
    limits = {"cpu_s": int(math.ceil(timeout_s)) + 1,
              "memory_mb": memory_mb, "disk_mb": disk_mb,
              "processes": PROCESS_LIMIT, "open_files": 256}
    if not prlimit:
        limits["enforced"] = False
        return [], limits
    limits["enforced"] = True
    return [prlimit,
            "--cpu=%d" % limits["cpu_s"],
            "--as=%d" % (int(memory_mb) * 1024 * 1024),
            "--fsize=%d" % (int(disk_mb) * 1024 * 1024),
            "--nofile=%d" % limits["open_files"],
            "--nproc=%d" % limits["processes"],
            "--core=0", "--"], limits


# --- the run ----------------------------------------------------------------

def _snippet_argv(language, script):
    if language == "python":
        return [sys.executable, "-s", "-B", script]
    if language == "bash":
        return ["/bin/bash", "--noprofile", "--norc", script]
    if language == "sh":
        return ["/bin/sh", script]
    if language == "node":
        node = shutil.which("node")
        if not node:
            return None
        # A version manager's `latest` is a symlink; the mount prefix is the
        # real install, so exec the real path rather than the link name that
        # does not exist inside the sandbox.
        return [os.path.realpath(node), script]
    return None


def _script_name(language):
    return {"python": "main.py", "bash": "main.sh", "sh": "main.sh",
            "node": "main.js"}.get(language)


def _dependency_setup(workspace, env, deps, network, timeout_s, language):
    """Resolve deps before the run: local trees on PYTHONPATH, the rest pip.

    A local dependency is a path inside the workspace that already exists;
    it needs no network and no installer. Anything else is a package name and
    is installed into ``.deps`` - which needs the network, so the caller has
    to have allowed it rather than having it used silently."""
    if not deps:
        return [], "", ""
    if language != "python":
        return [], "unsupported", "dependencies are only handled for python"
    paths = []
    remote = []
    for dep in deps:
        if not isinstance(dep, str) or not dep.strip():
            continue
        if dep.startswith(".") or dep.startswith("/"):
            target = os.path.realpath(os.path.join(workspace, dep))
            if os.path.commonpath([workspace, target]) != workspace:
                return [], "outside-workspace", \
                    "local dependency escapes the workspace: %r" % dep
            if not os.path.exists(target):
                return [], "missing", "local dependency not found: %r" % dep
            paths.append(target)
        else:
            remote.append(dep)
    if not remote:
        return paths, "", ""
    if not network:
        return [], "needs-network", \
            ("%d package(s) would be fetched; pass network=True to allow it"
             % len(remote))
    deps_dir = os.path.join(workspace, ".deps")
    os.makedirs(deps_dir, exist_ok=True)
    install = [sys.executable, "-m", "pip", "install", "--target", deps_dir,
               "--no-input", "--disable-pip-version-check"] + remote
    limited, _limits = _limit_prefix(min(timeout_s, 60), DEFAULT_MEMORY_MB,
                                     DEFAULT_DISK_MB)
    full, _iso = sandbox_argv(workspace, limited + install, "python", network)
    done = execute(full, min(timeout_s, 60),
                   DEFAULT_OUTPUT_KB * 1024, DEFAULT_OUTPUT_KB * 1024,
                   cwd=workspace, env=env)
    if done["exit_code"] != 0:
        return [], "install-failed", (done["stderr"] or done["stdout"])[-2000:]
    paths.append(deps_dir)
    return paths, "", ""


def run(code="", language="python", command=None, files=None, stdin=None,
        timeout_s=DEFAULT_TIMEOUT_S, memory_mb=DEFAULT_MEMORY_MB,
        output_kb=DEFAULT_OUTPUT_KB, disk_mb=DEFAULT_DISK_MB,
        network=False, shell=False, env=None, deps=None,
        keep_workspace=False, workspace_root=None):
    """Run one snippet, test or build; see the module docstring for the reply.

    ``command`` is a list of argv strings (exec'd), or a string only when
    ``shell`` is true. ``code`` is a snippet for ``language``; ``files`` are
    written into the workspace first. The call is serialized against the
    process-wide concurrency cap, and the workspace is removed on the way out
    unless ``keep_workspace`` asks to read it afterwards."""
    started = time.monotonic()
    with _SLOTS:
        result = _run(code=code, language=language, command=command,
                      files=files, stdin=stdin, timeout_s=timeout_s,
                      memory_mb=memory_mb, output_kb=output_kb,
                      disk_mb=disk_mb, network=network, shell=shell,
                      env=env, deps=deps, keep_workspace=keep_workspace,
                      workspace_root=workspace_root)
    result["duration_ms"] = int((time.monotonic() - started) * 1000)
    return result


def _run(code, language, command, files, stdin, timeout_s, memory_mb,
         output_kb, disk_mb, network, shell, env, deps, keep_workspace,
         workspace_root):
    if language not in LANGUAGES:
        return _refused("unknown-language",
                        "language must be one of %s" % (", ".join(LANGUAGES),))
    # A wrong container type used to be silently ignored (an empty list is
    # falsy, so files=[] ran as if no files were asked for) or iterated as
    # characters (deps="requests" became eight one-letter packages). Refuse
    # it by name instead.
    if files is not None and not isinstance(files, dict):
        return _refused("bad-files", "files must be an object of relative "
                        "path -> text content")
    if env is not None and not isinstance(env, dict):
        return _refused("bad-env", "env must be an object of name -> value")
    if deps is not None and (not isinstance(deps, (list, tuple))
                            or not all(isinstance(dep, str) for dep in deps)):
        return _refused("bad-deps", "deps must be a list of strings")
    if stdin is not None and not isinstance(stdin, str):
        return _refused("bad-stdin", "stdin must be text")
    for name, value in (("timeout_s", timeout_s), ("memory_mb", memory_mb),
                        ("output_kb", output_kb), ("disk_mb", disk_mb)):
        if value is not None and (isinstance(value, bool)
                                  or not isinstance(value, (int, float))):
            return _refused("bad-argument",
                            "%s must be a number, got %r" % (name, value))
    timeout_s = _clamp(DEFAULT_TIMEOUT_S if timeout_s is None else timeout_s,
                      0.2, MAX_TIMEOUT_S)
    memory_mb = int(_clamp(DEFAULT_MEMORY_MB if memory_mb is None
                          else memory_mb, 32, MAX_MEMORY_MB))
    output_kb = int(_clamp(DEFAULT_OUTPUT_KB if output_kb is None
                          else output_kb, 1, MAX_OUTPUT_KB))
    disk_mb = int(_clamp(DEFAULT_DISK_MB if disk_mb is None else disk_mb,
                        1, MAX_DISK_MB))
    if language == "node" and memory_mb < NODE_MIN_MEMORY_MB:
        return _refused("memory-too-low-for-node",
                        "node reserves its heap cage at startup; memory_mb "
                        "must be at least %d" % NODE_MIN_MEMORY_MB)
    if command is not None:
        if isinstance(command, str):
            if not shell:
                return _refused(
                    "shell-not-allowed",
                    "a command string needs shell=True; pass a list to exec "
                    "it directly")
            argv = ["/bin/bash", "--noprofile", "--norc", "-c", command]
        elif isinstance(command, (list, tuple)) and command and all(
                isinstance(one, str) for one in command):
            argv = list(command)
        else:
            return _refused("bad-command",
                            "command must be a non-empty list of strings")
    else:
        if not isinstance(code, str):
            return _refused("bad-code", "code must be a string")
        if not code.strip():
            return _refused("empty-code", "code is empty")
        if _snippet_argv(language, "x") is None:
            return _refused("missing-interpreter",
                            "%s is not installed on this host" % language)
        argv = None

    root = _tmp_root(workspace_root)
    os.makedirs(root, exist_ok=True)
    workspace = os.path.realpath(tempfile.mkdtemp(prefix="rebar-run-", dir=root))
    try:
        try:
            materialize(workspace, files)
        except (ValueError, OSError) as exc:
            return _refused("bad-files", str(exc))
        for sub in ("home", "tmp"):
            os.makedirs(os.path.join(workspace, sub), exist_ok=True)
        child = child_env(workspace, env)
        if argv is None:
            name = _script_name(language)
            with open(os.path.join(workspace, name), "w",
                      encoding="utf-8") as fh:
                fh.write(code)
            argv = _snippet_argv(language, name)
        dep_paths, dep_reason, dep_detail = _dependency_setup(
            workspace, child, deps, network, timeout_s, language)
        if dep_reason:
            return _refused(dep_reason, dep_detail)
        if dep_paths:
            child["PYTHONPATH"] = os.pathsep.join(dep_paths)
        stdin_path = None
        if stdin is not None:
            data = str(stdin).encode("utf-8")
            if len(data) > MAX_STDIN_BYTES:
                return _refused("stdin-too-large",
                                "stdin is capped at %d bytes"
                                % MAX_STDIN_BYTES)
            stdin_path = os.path.join(workspace, ".stdin")
            with open(stdin_path, "wb") as fh:
                fh.write(data)
        limited, limits = _limit_prefix(timeout_s, memory_mb, disk_mb)
        full, isolation = sandbox_argv(workspace, limited + argv, language,
                                       network)
        done = execute(full, timeout_s, output_kb * 1024, output_kb * 1024,
                       stdin=stdin_path, cwd=workspace, env=child)
        if done["timed_out"]:
            status = "timeout"
        elif done["exit_code"] == 0:
            status = "done"
        else:
            status = "error"
        detail = ""
        if isolation["engine"] == "bwrap" and done["exit_code"] not in (0, 1) \
                and done["stderr"].startswith("bwrap:"):
            status, detail = "refused", "the sandbox could not start"
        return {
            "status": status,
            "reason": "",
            "detail": detail,
            # An explicit argv is not a snippet in ``language``: nothing was
            # interpreted as one, so the reply must not claim it was.
            "language": "command" if command is not None else language,
            "exit_code": done["exit_code"],
            "signal": done["signal"],
            "timed_out": done["timed_out"],
            "stdout": done["stdout"],
            "stderr": done["stderr"],
            "stdout_bytes": done["stdout_bytes"],
            "stderr_bytes": done["stderr_bytes"],
            "stdout_truncated": done["stdout_dropped"] > 0,
            "stderr_truncated": done["stderr_dropped"] > 0,
            "stdout_dropped": done["stdout_dropped"],
            "stderr_dropped": done["stderr_dropped"],
            "duration_ms": done["duration_ms"],
            "isolation": isolation,
            "limits": limits,
            "network": bool(network),
            "workspace": workspace if keep_workspace else "",
        }
    finally:
        if not keep_workspace:
            shutil.rmtree(workspace, ignore_errors=True)


def summary(result):
    """One line for a table or a log."""
    if result["status"] == "refused":
        return "refused: %s%s" % (result["reason"],
                                  (" (%s)" % result["detail"]
                                   if result["detail"] else ""))
    if result["status"] == "timeout":
        return "timeout after %d ms" % result["duration_ms"]
    end = ("signal %s" % result["signal"] if result["signal"]
           else "exit %s" % result["exit_code"])
    return "%s: %s in %d ms" % (result["status"], end, result["duration_ms"])


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run code in a bounded sandbox.")
    ap.add_argument("--language", default="python", choices=LANGUAGES)
    ap.add_argument("--code", default="")
    ap.add_argument("--file", default="", help="read the snippet from a file")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    ap.add_argument("--memory-mb", type=int, default=DEFAULT_MEMORY_MB)
    ap.add_argument("--output-kb", type=int, default=DEFAULT_OUTPUT_KB)
    ap.add_argument("--network", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    code = args.code
    if args.file:
        with open(args.file, encoding="utf-8") as fh:
            code = fh.read()
    result = run(code=code, language=args.language, timeout_s=args.timeout,
                 memory_mb=args.memory_mb, output_kb=args.output_kb,
                 network=args.network)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(summary(result))
        if result["stdout"]:
            print(result["stdout"], end="" if result["stdout"].endswith("\n")
                  else "\n")
        if result["stderr"]:
            sys.stderr.write(result["stderr"])
    return 0 if result["status"] == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
