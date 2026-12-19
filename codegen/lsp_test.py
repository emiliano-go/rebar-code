"""The LSP adapter: framing, diagnostics on open/save, clear on close, exit.

  1. initialize advertises openClose + save synchronisation;
  2. didOpen of a bad document publishes findings, a good one publishes none;
  3. didSave re-reviews the given text, didClose clears the list;
  4. an unknown request is -32601, and shutdown/exit ends the process with 0;
  5. every stdout byte is a framed JSON-RPC message (no stray prints).

Run: python3 codegen/lsp_test.py
"""
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import pathlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "model"))

import lsp  # noqa: E402

FAILS = []
TOTAL = [0]

BAD = "import os\n\n\ndef f(a=[]):\n    return a\n"
GOOD = "def add(a, b):\n    return a + b\n"


def gate(name, ok, detail=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, detail))
    TOTAL[0] += 1
    if not ok:
        FAILS.append(name)


class Client:
    def __init__(self):
        self.proc = subprocess.Popen(
            [sys.executable, os.path.join(HERE, "lsp.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE)
        self.messages = queue.Queue()
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        while True:
            message = lsp.read_message(self.proc.stdout)
            self.messages.put(message)
            if message is None:
                return

    def send(self, message):
        body = json.dumps(message).encode("utf-8")
        self.proc.stdin.write(b"Content-Length: %d\r\n\r\n" % len(body))
        self.proc.stdin.write(body)
        self.proc.stdin.flush()

    def next(self, timeout=120):
        return self.messages.get(timeout=timeout)

    def until(self, predicate, timeout=120):
        """The next message matching predicate, skipping notifications."""
        while True:
            message = self.next(timeout)
            if message is None:
                return None
            if predicate(message):
                return message

    def stop(self):
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        return self.proc.returncode


def diagnostics_for(client, uri):
    message = client.until(
        lambda m: m.get("method") == "textDocument/publishDiagnostics"
        and (m.get("params") or {}).get("uri") == uri)
    return ((message or {}).get("params") or {}).get("diagnostics")


def test_session():
    client = Client()
    try:
        client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                     "params": {"capabilities": {},
                                "clientInfo": {"name": "test", "version": "0"}}})
        reply = client.until(lambda m: m.get("id") == 1)
        caps = ((reply or {}).get("result") or {}).get("capabilities") or {}
        sync = caps.get("textDocumentSync") or {}
        gate("initialize advertises openClose", sync.get("openClose") is True,
             sync)
        gate("initialize advertises save", bool(sync.get("save")), sync)
        client.send({"jsonrpc": "2.0", "method": "initialized", "params": {}})

        with tempfile.TemporaryDirectory() as tmp:
            bad_path = os.path.join(tmp, "bad.py")
            good_path = os.path.join(tmp, "good.py")
            bad_uri = pathlib.Path(bad_path).as_uri()
            good_uri = pathlib.Path(good_path).as_uri()

            client.send({"jsonrpc": "2.0", "method": "textDocument/didOpen",
                         "params": {"textDocument": {
                             "uri": bad_uri, "languageId": "python",
                             "version": 1, "text": BAD}}})
            found = diagnostics_for(client, bad_uri)
            gate("a bad document publishes diagnostics",
                 bool(found), found)
            gate("a diagnostic has a range and source",
                 bool(found) and found[0].get("range")
                 and found[0].get("source") == "rebar-code", found[:1])
            gate("a diagnostic names the finding",
                 bool(found) and "mutable default" in found[0].get(
                     "message", ""), found[:1])

            client.send({"jsonrpc": "2.0", "method": "textDocument/didOpen",
                         "params": {"textDocument": {
                             "uri": good_uri, "languageId": "python",
                             "version": 1, "text": GOOD}}})
            found = diagnostics_for(client, good_uri)
            gate("a good document publishes none", found == [], found)

            client.send({"jsonrpc": "2.0", "method": "textDocument/didSave",
                         "params": {"textDocument": {"uri": good_uri},
                                    "text": BAD}})
            found = diagnostics_for(client, good_uri)
            gate("didSave reviews the saved text", bool(found), found)

            client.send({"jsonrpc": "2.0", "method": "textDocument/didClose",
                         "params": {"textDocument": {"uri": good_uri}}})
            found = diagnostics_for(client, good_uri)
            gate("didClose clears the list", found == [], found)

        client.send({"jsonrpc": "2.0", "id": 9, "method": "no/such/method"})
        reply = client.until(lambda m: m.get("id") == 9)
        gate("an unknown request is -32601",
             ((reply or {}).get("error") or {}).get("code") == -32601, reply)

        client.send({"jsonrpc": "2.0", "id": 10, "method": "shutdown"})
        reply = client.until(lambda m: m.get("id") == 10)
        gate("shutdown answers null", (reply or {}).get("result") is None, reply)
        client.send({"jsonrpc": "2.0", "method": "exit"})
    finally:
        code = client.stop()
    gate("shutdown then exit is 0", code == 0, code)


def test_exit_without_shutdown():
    client = Client()
    try:
        client.send({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                     "params": {"capabilities": {}}})
        client.until(lambda m: m.get("id") == 1)
        client.send({"jsonrpc": "2.0", "method": "exit"})
    finally:
        code = client.stop()
    gate("exit without shutdown is 1", code == 1, code)


def main():
    test_session()
    test_exit_without_shutdown()
    print("LSP-DONE %d/%d" % (TOTAL[0] - len(FAILS), TOTAL[0]))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
