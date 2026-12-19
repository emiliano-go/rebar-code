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
    phase       compile or run for the last stage that ran
    stages      the stages that ran, in order
    isolation   what actually confined the run, per dimension
    limits      the caps that were applied
    reason      a short refusal reason when status is refused, else ""

Languages are a table, not an if-chain: interpreted snippets run directly and
compiled ones run their compile stage then their run stage under one deadline.
Runtimes that reserve address space at startup (node, the JVM, Go, Rust) carry
a measured memory floor and refuse a cap below it with the floor named.

Isolation is reported, never assumed: bubblewrap is used when present, a
plain network namespace when it is not (if unshare works), and otherwise only
rlimits plus the workspace cwd. The last case cannot block the network, and
``isolation`` says so rather than calling it blocked. A caller can read
``isolation`` to know which of those happened rather than trusting a policy
flag.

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
#: Modern language runtimes reserve address space before they run a line:
#: node and the JVM need 2 GiB of RLIMIT_AS just to start, and Go needs 1 GiB.
#: The default is the smallest round cap that lets every supported runtime
#: start, still bounded by MAX_MEMORY_MB.
DEFAULT_MEMORY_MB = 2048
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

LANGUAGES = ("python", "bash", "sh", "node", "bun", "ruby", "perl", "lua",
             "php", "typescript", "go", "rust", "c", "cpp", "java", "sql",
             "command")

#: Accepted spellings that mean an existing language. The canonical name is
#: what the reply and the schema use, but a caller saying "javascript" should
#: not be told the language does not exist.
LANGUAGE_ALIASES = {
    "javascript": "node", "js": "node", "python3": "python", "py": "python",
    "shell": "bash", "bash.sh": "bash",
}

#: Runtimes that reserve address space before they run a line. RLIMIT_AS is
#: counted in virtual bytes, so a low cap kills the runtime at startup with a
#: misleading native error instead of limiting the program.  These are the
#: measured floors for a trivial program on this host.
RUNTIME_MIN_MEMORY_MB = {
    "node": 2048, "typescript": 2048, "go": 1024, "rust": 2048, "java": 2048,
}

#: The same floors for an explicit command, keyed by the executable's name.
COMMAND_MIN_MEMORY_MB = {
    "node": 2048, "npm": 2048, "npx": 2048, "go": 1024, "rustc": 2048,
    "cargo": 2048, "java": 2048, "javac": 2048,
}

SANDBOX_MODES = ("auto", "bwrap", "unshare", "rlimit")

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

#: How each snippet language is turned into one or more commands. A stage is
#: ``(phase, argv template)``; ``{name}`` slots are filled from the resolved
#: binaries and the workspace paths. Compilation is a stage, not a separate
#: API, so the same deadline and sandbox cover "compile then run".
_RUNTIME = {
    "python": {"ext": ".py", "bins": ("python",),
               "stages": (("run", ("{python}", "-s", "-B", "{src}")),)},
    "bash": {"ext": ".sh", "bins": ("bash",),
             "stages": (("run", ("{bash}", "--noprofile", "--norc",
                                 "{src}")),)},
    "sh": {"ext": ".sh", "bins": ("sh",),
           "stages": (("run", ("{sh}", "{src}")),)},
    "node": {"ext": ".js", "bins": ("node",),
             "stages": (("run", ("{node}", "{src}")),)},
    "bun": {"ext": ".js", "bins": ("bun",),
            "stages": (("run", ("{bun}", "{src}")),)},
    "ruby": {"ext": ".rb", "bins": ("ruby",),
             "stages": (("run", ("{ruby}", "{src}")),)},
    "perl": {"ext": ".pl", "bins": ("perl",),
             "stages": (("run", ("{perl}", "{src}")),)},
    "lua": {"ext": ".lua", "bins": ("lua",),
            "stages": (("run", ("{lua}", "{src}")),)},
    "php": {"ext": ".php", "bins": ("php",),
            "stages": (("run", ("{php}", "{src}")),)},
    "typescript": {
        "ext": ".ts", "bins": ("esbuild", "node"),
        "stages": (("compile", ("{esbuild}", "{src}", "--format=cjs",
                                "--outfile={out_js}")),
                   ("run", ("{node}", "{out_js}")))},
    "go": {"ext": ".go", "bins": ("go",), "env": {"GO111MODULE": "off"},
           "stages": (("run", ("{go}", "run", "{src}")),)},
    "rust": {"ext": ".rs", "bins": ("rustc",),
             "stages": (("compile", ("{rustc}", "--edition", "2021", "-o",
                                     "{bin}", "{src}")),
                        ("run", ("{bin}",)))},
    "c": {"ext": ".c", "bins": ("gcc",),
          "stages": (("compile", ("{gcc}", "-O0", "-o", "{bin}", "{src}",
                                  "-lm")),
                     ("run", ("{bin}",)))},
    "cpp": {"ext": ".cpp", "bins": ("g++",),
            "stages": (("compile", ("{g++}", "-O0", "-o", "{bin}", "{src}")),
                       ("run", ("{bin}",)))},
    "java": {"ext": ".java", "name": "{type}.java", "bins": ("javac", "java"),
             "stages": (("compile", ("{javac}", "-d", "{dir}", "{src}")),
                        ("run", ("{java}", "-cp", "{dir}", "{type}")))},
    "sql": {"ext": ".sql", "bins": ("sqlite3",),
            "stages": (("run", ("{sqlite3}", "-bail", ":memory:")),),
            "stdin": ".read {src}\n"},
}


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


def _canonical_language(language):
    if not isinstance(language, str):
        return language
    name = language.strip().lower()
    return LANGUAGE_ALIASES.get(name, name)


def _inside(root, path):
    """True when path is root or below it, on any platform."""
    try:
        return os.path.commonpath([root, path]) == root
    except ValueError:  # different drives on Windows
        return False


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
    def prefix_of(found):
        parent = os.path.dirname(os.path.realpath(found))
        if os.path.basename(parent) in ("bin", "sbin", "Scripts"):
            prefix = os.path.dirname(parent)
        else:
            prefix = parent
        home = os.path.realpath(os.path.expanduser("~"))
        if not prefix or prefix == os.sep or prefix == home:
            return parent
        return os.path.abspath(prefix)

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
            # Mount the path the caller named as well as its real prefix: a
            # version manager's `latest/bin/node` is a symlink outside the
            # real install root, and the argv still names the symlink.
            wanted.add(os.path.dirname(os.path.abspath(found)))
            wanted.add(prefix_of(found))
    # PATH always starts with this interpreter's own bin, so its prefix has to
    # exist for a command like `bash -c pytest` to resolve the same tools the
    # caller sees. It is mounted read-only, like every other prefix here.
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


def _sandbox_mode():
    return (os.environ.get("REBAR_RUN_SANDBOX", "auto") or "auto").strip().lower()


def _sandbox_denial(mode, network):
    """(reason, detail) when an explicitly requested engine cannot be used."""
    if mode not in SANDBOX_MODES:
        return ("bad-sandbox-mode",
                "REBAR_RUN_SANDBOX must be one of %s"
                % ", ".join(SANDBOX_MODES))
    if mode == "bwrap" and not shutil.which("bwrap"):
        return "sandbox-unavailable", "bubblewrap (bwrap) is not installed"
    if mode == "unshare":
        if not shutil.which("unshare"):
            return "sandbox-unavailable", "unshare is not installed"
        if network:
            return ("sandbox-unavailable",
                    "unshare mode cannot share the host network")
    return "", ""


def sandbox_argv(workspace, argv, language, network):
    """Wrap a command in the strongest confinement this host can provide.

    Returns ``(argv, isolation)``. The isolation dict names the engine and
    what each dimension got, so a caller never has to infer from a flag
    whether the network was actually unshared."""
    mode = _sandbox_mode()
    if mode not in SANDBOX_MODES:
        return argv, {"engine": "none", "requested": mode,
                      "filesystem": "none", "network": "unavailable",
                      "pids": "shared", "error": "bad-sandbox-mode"}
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
            "requested": mode,
            "filesystem": "workspace-writable, host read-only",
            "network": "allowed" if network else "blocked",
            "pids": "namespace",
        }
    if mode == "bwrap":
        return argv, {"engine": "none", "requested": mode,
                      "filesystem": "none", "network": "unavailable",
                      "pids": "shared", "error": "bwrap-unavailable"}
    unshare = shutil.which("unshare")
    if mode in ("auto", "unshare") and unshare and not network:
        return ([unshare, "--user", "--map-root-user", "--net", "--"] + argv,
                {"engine": "unshare", "requested": mode,
                 "filesystem": "none (cwd only)",
                 "network": "blocked", "pids": "shared"})
    if mode == "unshare":
        return argv, {"engine": "none", "requested": mode,
                      "filesystem": "none", "network": "unavailable",
                      "pids": "shared", "error": "unshare-unavailable"}
    return argv, {"engine": "rlimit", "requested": mode,
                  "filesystem": "none (cwd only)",
                  "network": "unavailable", "pids": "shared"}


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

def _which(name):
    if name == "python":
        return sys.executable if os.path.exists(sys.executable) else ""
    return shutil.which(name) or ""


def _runtime_bins(spec):
    """Resolve a runtime's executables once, and name the ones missing."""
    bins, missing = {}, []
    for name in spec.get("bins", ()):
        found = _which(name)
        if found:
            # A version manager's `latest` is a symlink; the mount prefix is
            # the real install, so exec the real path.
            bins[name] = os.path.realpath(found)
        else:
            missing.append(name)
    return bins, missing


def _java_type(code):
    m = re.search(r"\bpublic\s+(?:final\s+|abstract\s+)?"
                  r"(?:class|interface|enum|record)\s+(\w+)", code)
    if m:
        return m.group(1)
    m = re.search(r"\b(?:class|interface|enum|record)\s+(\w+)", code)
    return m.group(1) if m else "Main"


def _jvm_opts(memory_mb):
    """Bounded JVM options: the JVM reserves far more address space than it uses.

    Without explicit heap/metaspace/code-cache bounds, ``java`` cannot start
    under any RLIMIT_AS this runner allows. These are the measured values that
    fit a 2048 MiB cap while leaving the program a real 512 MiB heap.
    """
    heap = max(64, min(512, int(memory_mb) // 4))
    metaspace = max(32, min(128, int(memory_mb) // 16))
    return ["-Xmx%dm" % heap, "-Xms16m",
            "-XX:MaxMetaspaceSize=%dm" % metaspace,
            "-XX:ReservedCodeCacheSize=64m", "-Xss1m",
            "-XX:+UseSerialGC"]


def _jvm_command(argv, memory_mb):
    """Add bounded JVM options to a direct java/javac command."""
    if not argv:
        return argv, []
    base = os.path.basename(argv[0]).lower()
    if base.endswith(".exe"):
        base = base[:-4]
    if base not in ("java", "javac"):
        return argv, []
    opts = _jvm_opts(memory_mb)
    if base == "javac":
        return [argv[0]] + ["-J" + one for one in opts] + list(argv[1:]), opts
    return [argv[0]] + opts + list(argv[1:]), opts


def _memory_floor(language, argv=None):
    """(MiB, short name) a runtime needs before it can even start."""
    if language == "command":
        if not argv:
            return 0, ""
        base = os.path.basename(argv[0]).lower()
        if base.endswith(".exe"):
            base = base[:-4]
        return COMMAND_MIN_MEMORY_MB.get(base, 0), base
    return RUNTIME_MIN_MEMORY_MB.get(language, 0), language


def _memory_refusal(memory_mb, floor, name):
    reason = ("memory-too-low-for-node" if name == "node"
              else "memory-too-low-for-%s" % (name or "runtime"))
    return _refused(
        reason,
        "%s reserves address space at startup; memory_mb must be at least "
        "%d (got %d)" % (name or "runtime", floor, memory_mb),
        limits={"memory_mb": memory_mb, "min_memory_mb": floor})


def _script_name(language, code=""):
    spec = _RUNTIME.get(language)
    if not spec:
        return None
    return spec.get("name", "main{ext}").format(
        ext=spec["ext"], type=_java_type(code))


def _fill(template, values):
    return [part.format(**values) if "{" in part else part
            for part in template]


def _snippet_plan(language, script, code, memory_mb):
    """(stages, reason) for a snippet; a stage is a phase plus an argv."""
    spec = _RUNTIME.get(language)
    if spec is None:
        return None, "no runner for %s" % language
    bins, missing = _runtime_bins(spec)
    if missing:
        return None, "missing: " + ", ".join(missing)
    place = {"src": script, "dir": ".", "bin": "./prog", "out_js": "out.js",
             "type": _java_type(code)}
    place.update(bins)
    stages = []
    for phase, template in spec["stages"]:
        argv = _fill(template, place)
        if language == "java":
            opts = _jvm_opts(memory_mb)
            if phase == "compile":
                argv = [argv[0]] + ["-J" + one for one in opts] + argv[1:]
            else:
                argv = [argv[0]] + opts + argv[1:]
        stage = {"phase": phase, "argv": argv}
        if phase == "run":
            stage["stdin"] = "user"
            if spec.get("stdin"):
                stage["stdin_text"] = spec["stdin"].format(src=script)
        stages.append(stage)
    return stages, ""


def runtime_info():
    """What can run here, without starting anything."""
    out = {}
    for language in LANGUAGES:
        if language == "command":
            continue
        spec = _RUNTIME[language]
        bins, missing = _runtime_bins(spec)
        out[language] = {
            "available": not missing,
            "bins": bins,
            "missing": missing,
            "min_memory_mb": RUNTIME_MIN_MEMORY_MB.get(language, 0),
        }
    return out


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
    paths, remote, local_flags = [], [], []
    for dep in deps:
        if not isinstance(dep, str) or not dep.strip():
            continue
        value = dep.strip()
        # A dependency is data for pip, never another pip option.
        if value.startswith("-") or any(ch in value for ch in "\r\n\0"):
            return [], "bad-dependency", \
                "dependency must be a package spec or a workspace path: %r" % dep
        if value.startswith(".") or value.startswith("/"):
            target = os.path.realpath(os.path.join(workspace, value))
            if not _inside(workspace, target):
                return [], "outside-workspace", \
                    "local dependency escapes the workspace: %r" % dep
            if not os.path.exists(target):
                return [], "missing", "local dependency not found: %r" % dep
            if os.path.isdir(target):
                paths.append(target)
            else:
                # A wheel/sdist in the workspace is installed offline.
                remote.append(target)
                local_flags.append(True)
        else:
            remote.append(value)
            local_flags.append(False)
    if not remote:
        return paths, "", ""
    all_local = all(local_flags)
    if not network and not all_local:
        return [], "needs-network", \
            ("%d package(s) would be fetched; pass network=True to allow it"
             % sum(1 for flag in local_flags if not flag))
    deps_dir = os.path.join(workspace, ".deps")
    os.makedirs(deps_dir, exist_ok=True)
    install = [sys.executable, "-m", "pip", "install", "--target", deps_dir,
               "--no-input", "--disable-pip-version-check",
               "--no-warn-script-location"]
    if all_local:
        install += ["--no-index"]
    install += ["--"] + remote
    limited, _limits = _limit_prefix(min(timeout_s, 60), DEFAULT_MEMORY_MB,
                                     DEFAULT_DISK_MB)
    full, _iso = sandbox_argv(workspace, limited + install, "python", network)
    if _iso.get("error"):
        return [], "sandbox-unavailable", _iso["error"]
    install_env = dict(env)
    install_env["PIP_NO_INPUT"] = "1"
    done = execute(full, min(timeout_s, 60),
                   DEFAULT_OUTPUT_KB * 1024, DEFAULT_OUTPUT_KB * 1024,
                   cwd=workspace, env=install_env)
    if done["exit_code"] != 0:
        return [], "install-failed", (done["stderr"] or done["stdout"])[-2000:]
    paths.append(deps_dir)
    return paths, "", ""


def _merge_text(parts, key, cap):
    """Join one stream across stages, keeping the byte cap and the true total."""
    text = "".join(part.get(key, "") for part in parts)
    raw = text.encode("utf-8")
    captured = sum(part.get(key + "_bytes", 0) for part in parts)
    if len(raw) > cap:
        text = raw[:cap].decode("utf-8", "replace")
        captured = min(captured, cap)
    total = sum(part.get(key + "_total_bytes", 0) for part in parts)
    dropped = sum(part.get(key + "_dropped", 0) for part in parts)
    if len(raw) > cap:
        dropped += len(raw) - cap
    return text, dropped, total, captured


def _run_stages(workspace, stages, deadline, output_kb, stdin_path, env,
                language, network, memory_mb, disk_mb, started):
    """Run compile/run stages under one deadline and one sandbox policy."""
    cap = output_kb * 1024
    parts, attempted = [], []
    isolation, limits, phase = {}, {}, "none"
    timed_out = False
    for stage in stages:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            timed_out = True
            break
        exe = stage["argv"][0] if stage.get("argv") else ""
        if isinstance(exe, str) and (
                os.sep in exe or (os.altsep and os.altsep in exe)):
            probe = exe if os.path.isabs(exe) else os.path.join(workspace, exe)
            if not os.path.isfile(probe) or not os.access(probe, os.X_OK):
                return None, {"engine": "", "error": "exec-failed",
                              "detail": "cannot execute %r" % exe}
        limited, limits = _limit_prefix(remaining, memory_mb, disk_mb)
        full, isolation = sandbox_argv(workspace, limited + stage["argv"],
                                       language, network)
        if isolation.get("error"):
            return None, isolation
        feed = None
        if stage.get("stdin") == "user":
            feed = stdin_path
        if stage.get("stdin_text") is not None:
            feed = stage["stdin_text"].encode("utf-8")
        try:
            done = execute(full, remaining, cap, cap, stdin=feed,
                           cwd=workspace, env=env)
        except OSError as exc:
            return None, {"engine": isolation.get("engine", ""),
                          "error": "exec-failed",
                          "detail": str(exc)[:300]}
        if done["exit_code"] == 127 and done["stderr"].startswith(
                ("prlimit: failed to execute", "bwrap: execvp",
                 "unshare: failed to execute")):
            return None, {"engine": isolation.get("engine", ""),
                          "error": "exec-failed",
                          "detail": done["stderr"].strip()[:300]}
        done["phase"] = stage["phase"]
        parts.append(done)
        attempted.append(stage["phase"])
        phase = stage["phase"]
        if done["timed_out"] or done["exit_code"] != 0:
            break
    last = parts[-1] if parts else {
        "exit_code": None, "signal": "", "timed_out": True,
    }
    timed_out = timed_out or any(part["timed_out"] for part in parts)
    out, out_dropped, out_total, out_bytes = _merge_text(parts, "stdout", cap)
    err, err_dropped, err_total, err_bytes = _merge_text(parts, "stderr", cap)
    limits = dict(limits)
    limits["stages"] = len(attempted)
    return {
        "exit_code": last.get("exit_code"),
        "signal": last.get("signal", ""),
        "timed_out": timed_out,
        "stdout": out, "stderr": err,
        "stdout_bytes": out_bytes,
        "stderr_bytes": err_bytes,
        "stdout_total_bytes": out_total,
        "stderr_total_bytes": err_total,
        "stdout_dropped": out_dropped,
        "stderr_dropped": err_dropped,
        "duration_ms": int((time.monotonic() - started) * 1000),
        "phase": phase,
        "stages": attempted,
        "isolation": isolation,
        "limits": limits,
    }, None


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
    started = time.monotonic()
    language = _canonical_language(language)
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
    timeout_s = _clamp(timeout_s, 0.2, MAX_TIMEOUT_S)
    memory_mb = int(_clamp(memory_mb, 32, MAX_MEMORY_MB))
    output_kb = int(_clamp(output_kb, 1, MAX_OUTPUT_KB))
    disk_mb = int(_clamp(disk_mb, 1, MAX_DISK_MB))
    mode = _sandbox_mode()
    reason, detail = _sandbox_denial(mode, bool(network))
    if reason:
        return _refused(reason, detail, isolation={"requested": mode})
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
        floor, floor_name = _memory_floor("command", argv)
        if memory_mb < floor:
            return _memory_refusal(memory_mb, floor, floor_name)
        argv, jvm_opts = _jvm_command(argv, memory_mb)
        stages = [{"phase": "run", "argv": argv, "stdin": "user"}]
        script = None
    else:
        if not isinstance(code, str):
            return _refused("bad-code", "code must be a string")
        if not code.strip():
            return _refused("empty-code", "code is empty")
        floor, floor_name = _memory_floor(language)
        if memory_mb < floor:
            return _memory_refusal(memory_mb, floor, floor_name)
        script = _script_name(language, code)
        stages, why = _snippet_plan(language, script, code, memory_mb)
        if stages is None:
            return _refused("missing-interpreter", why)
        jvm_opts = _jvm_opts(memory_mb) if language == "java" else []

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
        if script is not None:
            spec = _RUNTIME.get(language) or {}
            child.update(spec.get("env") or {})
            with open(os.path.join(workspace, script), "w",
                      encoding="utf-8") as fh:
                fh.write(code)
        deadline = started + timeout_s
        remaining = deadline - time.monotonic()
        dep_paths, dep_reason, dep_detail = _dependency_setup(
            workspace, child, deps, network, max(0.2, remaining), language)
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
        done, sandbox_error = _run_stages(
            workspace, stages, deadline, output_kb, stdin_path, child,
            language, bool(network), memory_mb, disk_mb, started)
        if done is None:
            if (sandbox_error or {}).get("error") == "exec-failed":
                return _refused("exec-failed",
                                (sandbox_error or {}).get("detail", ""),
                                isolation=sandbox_error)
            return _refused("sandbox-unavailable",
                            "the sandbox could not start",
                            isolation=sandbox_error)
        isolation = done["isolation"]
        if done["timed_out"]:
            status = "timeout"
        elif done["exit_code"] == 0:
            status = "done"
        else:
            status = "error"
        detail = ""
        engine = isolation.get("engine", "")
        if done["exit_code"] != 0 and (
                (engine == "bwrap" and done["stderr"].startswith("bwrap:"))
                or (engine == "unshare"
                    and done["stderr"].startswith("unshare:"))):
            status, detail = "refused", "the sandbox could not start"
        limits = dict(done["limits"])
        if jvm_opts:
            limits["jvm_opts"] = jvm_opts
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
            "stdout_total_bytes": done["stdout_total_bytes"],
            "stderr_total_bytes": done["stderr_total_bytes"],
            "phase": done["phase"],
            "stages": done["stages"],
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
