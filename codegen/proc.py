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
import selectors
import signal
import subprocess
import tempfile
import time

READ_CHUNK = 65536


def _drain(pipe, state, cap):
    """Read what is ready, keeping at most cap bytes and counting the rest."""
    while True:
        try:
            chunk = os.read(pipe.fileno(), READ_CHUNK)
        except BlockingIOError:
            return True
        except OSError:
            return False
        if not chunk:
            return False
        room = cap - len(state["data"])
        if room > 0:
            state["data"] += chunk[:room]
        state["dropped"] += max(0, len(chunk) - max(0, room))
        if len(chunk) < READ_CHUNK:
            return True


def _kill_group(pgid, proc):
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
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
    proc = subprocess.Popen(
        argv, cwd=cwd, env=env, stdin=stream,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        start_new_session=True, close_fds=True)
    pgid = os.getpgid(proc.pid)
    selector = selectors.DefaultSelector()
    states = {"out": {"data": b"", "dropped": 0},
              "err": {"data": b"", "dropped": 0}}
    caps = {"out": out_cap, "err": err_cap}
    for name, pipe in (("out", proc.stdout), ("err", proc.stderr)):
        os.set_blocking(pipe.fileno(), False)
        selector.register(pipe, selectors.EVENT_READ, name)
    deadline = started + timeout_s
    timed_out = False
    killed = False
    grace = None
    try:
        while selector.get_map():
            now = time.monotonic()
            if not timed_out and now >= deadline:
                timed_out = True
                _kill_group(pgid, proc)
                killed = True
                grace = now + 2.0
            elif not killed and proc.poll() is not None:
                # The leader is gone; anything still holding the pipes is a
                # leftover, and a command ends when its leader ends.
                _kill_group(pgid, proc)
                killed = True
                grace = now + 2.0
            if grace is not None and now >= grace and selector.get_map():
                break
            wait = 0.05
            if not timed_out:
                wait = max(0.0, min(wait, deadline - now))
            for key, _events in selector.select(wait):
                if not _drain(key.fileobj, states[key.data], caps[key.data]):
                    selector.unregister(key.fileobj)
    finally:
        selector.close()
        if stdin_file is not None:
            stdin_file.close()
    if proc.poll() is None:
        _kill_group(pgid, proc)
        timed_out = timed_out or time.monotonic() >= deadline
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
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
        "stdout_dropped": states["out"]["dropped"],
        "stderr_dropped": states["err"]["dropped"],
        "duration_ms": int((time.monotonic() - started) * 1000),
    }
