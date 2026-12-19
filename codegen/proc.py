"""Run one command and keep a bounded, honest record of what it did.

Every place in this branch that shells out needs the same three things: a
deadline that kills the whole process group (not just the child that was
started), output caps that do not deadlock a chatty program, and a record of
the exit status that distinguishes a signal from an exit code. This module is
that one implementation; ``runner.py`` adds the sandbox around it, and the
lint and version probes use it directly.

``execute`` returns a dict rather than raising on a nonzero exit: a linter
that finds a problem and a linter that crashed are both answers, and the
caller is the one that knows which statuses it accepts.
"""
import os
import signal
import subprocess
import tempfile
import threading
import time

READ_CHUNK = 65536
JOIN_GRACE_S = 2.0


def _consume(pipe, state, cap):
    """Read one pipe to EOF, keeping at most cap bytes and counting the rest.

    A reader thread per stream is deliberately boring: ``select`` on a pipe is
    not portable to Windows, and the thread is blocked in the kernel rather
    than spinning. The child cannot deadlock on a full pipe because this
    drains it while the process runs.
    """
    while True:
        try:
            chunk = os.read(pipe.fileno(), READ_CHUNK)
        except OSError:
            return
        if not chunk:
            return
        state["total"] += len(chunk)
        room = cap - len(state["data"])
        if room > 0:
            state["data"] += chunk[:room]
        state["dropped"] += max(0, len(chunk) - max(0, room))


def _popen_kwargs():
    """A new process group on each platform, without pretending they match."""
    if os.name == "posix":
        return {"start_new_session": True}
    if os.name == "nt":
        return {"creationflags": getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    return {}


def _kill_tree(proc, pgid):
    """Kill the child and everything it started, best effort."""
    if os.name == "posix" and pgid is not None:
        try:
            os.killpg(pgid, signal.SIGKILL)
            return
        except OSError:
            pass
    if os.name == "nt":
        # taskkill /T is the Windows equivalent of killing the process tree;
        # it is best effort because the process may already be gone.
        try:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=5)
            return
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        proc.kill()
    except OSError:
        pass


def execute(argv, timeout_s, out_cap=65536, err_cap=65536, stdin=None,
            cwd=None, env=None):
    """Run argv once; return exit status, capped output and timing.

    ``stdin`` is None for a closed stream, bytes for that exact input, or a
    path to an existing file. Bytes go through a temporary file, so a child
    that never reads cannot block the writer. Output is read while the child
    runs; on the deadline the process group is killed, so a child that
    forked cannot outlive the call."""
    started = time.monotonic()
    stdin_file = None
    if stdin is None:
        stream = subprocess.DEVNULL
    elif isinstance(stdin, (bytes, bytearray)):
        stdin_file = tempfile.TemporaryFile()
        stdin_file.write(stdin)
        stdin_file.seek(0)
        stream = stdin_file
    else:
        stdin_file = open(stdin, "rb")
        stream = stdin_file
    try:
        proc = subprocess.Popen(
            argv, cwd=cwd, env=env, stdin=stream,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            close_fds=True, **_popen_kwargs())
    except BaseException:
        if stdin_file is not None:
            stdin_file.close()
        raise
    try:
        pgid = os.getpgid(proc.pid) if os.name == "posix" else None
    except OSError:
        pgid = None
    states = {"out": {"data": b"", "dropped": 0, "total": 0},
              "err": {"data": b"", "dropped": 0, "total": 0}}
    caps = {"out": out_cap, "err": err_cap}
    readers = []
    for name, pipe in (("out", proc.stdout), ("err", proc.stderr)):
        reader = threading.Thread(
            target=_consume, args=(pipe, states[name], caps[name]),
            name="rebar-proc-%s" % name, daemon=True)
        reader.start()
        readers.append(reader)
    deadline = started + timeout_s
    timed_out = False
    try:
        proc.wait(timeout=max(0.0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_tree(proc, pgid)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    else:
        # The leader is gone; anything still holding the pipes is a leftover,
        # and a command ends when its leader ends.
        _kill_tree(proc, pgid)
    finally:
        if stdin_file is not None:
            stdin_file.close()
    for reader in readers:
        reader.join(JOIN_GRACE_S)
    for pipe in (proc.stdout, proc.stderr):
        try:
            pipe.close()
        except OSError:
            pass
    rc = proc.returncode
    sig = ""
    if rc is not None and rc < 0:
        try:
            sig = signal.Signals(-rc).name
        except ValueError:
            sig = "SIG%d" % -rc
    return {
        "exit_code": rc if rc is not None and rc >= 0 else None,
        "signal": sig,
        "timed_out": timed_out,
        "stdout": states["out"]["data"].decode("utf-8", "replace"),
        "stderr": states["err"]["data"].decode("utf-8", "replace"),
        "stdout_bytes": len(states["out"]["data"]),
        "stderr_bytes": len(states["err"]["data"]),
        "stdout_total_bytes": states["out"]["total"],
        "stderr_total_bytes": states["err"]["total"],
        "stdout_dropped": states["out"]["dropped"],
        "stderr_dropped": states["err"]["dropped"],
        "duration_ms": int((time.monotonic() - started) * 1000),
    }
