"""The code review as LSP diagnostics, so any editor gets it for free.

MCP needs a client that speaks MCP; every editor already speaks LSP. This
server is deliberately small: it publishes diagnostics for a document when it
is opened and saved, clears them when it is closed, and does nothing else:

    python3 codegen/lsp.py          # stdio, Content-Length framed JSON-RPC

    initialize          textDocumentSync openClose + save, no formatting
    didOpen/didSave     review the document text and publishDiagnostics
    didClose            publish an empty list
    shutdown/exit       the standard pair

It is read-only, like the MCP tools it wraps: no code action, no edit, no
write. Diagnostics are capped so a pathological file cannot flood a buffer.
Review runs in this process, one document at a time; a very large file
delays the next message rather than being dropped.
"""

import json
import os
import sys
import tempfile
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "model"))

import server  # noqa: E402

MAX_DIAGNOSTICS = 200
SEVERITY_ERROR = 1
SEVERITY_WARNING = 2


def log(message):
    sys.stderr.write("rebar-code-lsp: %s\n" % message)
    sys.stderr.flush()


# --- framing -----------------------------------------------------------------

def read_message(stream):
    """One Content-Length framed JSON-RPC message, or None at end of input."""
    headers = {}
    while True:
        line = stream.readline()
        if not line:
            return None
        line = line.decode("ascii", "replace").strip()
        if not line:
            break
        key, _, value = line.partition(":")
        headers[key.strip().lower()] = value.strip()
    try:
        length = int(headers.get("content-length", "0"))
    except ValueError:
        return None
    body = stream.read(length)
    if not body:
        return None
    try:
        return json.loads(body.decode("utf-8"))
    except ValueError:
        return None


def send(message):
    body = json.dumps(message).encode("utf-8")
    out = sys.stdout.buffer
    out.write(b"Content-Length: %d\r\n\r\n" % len(body))
    out.write(body)
    out.flush()


def respond(request_id, result):
    send({"jsonrpc": "2.0", "id": request_id, "result": result})


def error(request_id, code, message):
    send({"jsonrpc": "2.0", "id": request_id,
          "error": {"code": code, "message": message}})


def notify(method, params):
    send({"jsonrpc": "2.0", "method": method, "params": params})


# --- documents ---------------------------------------------------------------

def uri_to_path(uri):
    """file:// URI to a local path; None for a scheme we cannot review."""
    parsed = urllib.parse.urlparse(uri)
    if parsed.scheme != "file":
        return None
    path = urllib.parse.unquote(parsed.path)
    if parsed.netloc:
        path = "//" + parsed.netloc + path
    return path


def diagnostic(finding, mode):
    line = int(finding.get("line") or 0)
    start = max(0, line - 1)
    engine = finding.get("engine") or ""
    message = finding.get("message") or ""
    return {
        "range": {"start": {"line": start, "character": 0},
                  "end": {"line": start + 1, "character": 0}},
        "severity": (SEVERITY_ERROR if mode == "security"
                     else SEVERITY_WARNING),
        "source": "rebar-code",
        "code": finding.get("code") or engine or "review",
        "message": ("%s [%s]" % (message, engine)) if engine else message,
    }


def review_diagnostics(path, text, mode):
    """Run the same review the MCP tool runs, and map findings to diagnostics."""
    suffix = os.path.splitext(path)[1] or ".py"
    fd, tmp = tempfile.mkstemp(prefix="rebar-lsp-", suffix=suffix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        payload = server.HANDLERS["code_review"]({"target": tmp, "mode": mode})
    except Exception as exc:  # a review failure is a log line, not a crash
        log("review failed for %s: %s: %s" % (path, type(exc).__name__, exc))
        return [], "review failed"
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass
    if payload.get("status") != "done":
        return [], payload.get("reason") or payload.get("status") or "unavailable"
    seen, out = set(), []
    for finding in payload.get("findings") or []:
        item = diagnostic(finding, mode)
        key = (item["range"]["start"]["line"], item["code"], item["message"])
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
        if len(out) >= MAX_DIAGNOSTICS:
            break
    return out, ""


# --- protocol ----------------------------------------------------------------

def publish(uri, diagnostics):
    notify("textDocument/publishDiagnostics",
           {"uri": uri, "diagnostics": diagnostics})


class Session:
    def __init__(self):
        self.documents = {}   # uri -> text, for open documents
        self.shutdown = False

    def handle(self, message):
        """One message; returns the process exit code, or None to keep going."""
        method = message.get("method")
        request_id = message.get("id")
        params = message.get("params") or {}

        if method == "initialize":
            respond(request_id, {
                "capabilities": {
                    "textDocumentSync": {"openClose": True, "change": 0,
                                         "save": {"includeText": True}},
                },
                "serverInfo": {"name": "rebar-code-lsp", "version": "0.1.0"},
            })
            return None
        if method == "shutdown":
            self.shutdown = True
            respond(request_id, None)
            return None
        if method == "exit":
            return 0 if self.shutdown else 1
        if method in ("initialized", "workspace/didChangeConfiguration",
                      "$/cancelRequest", "textDocument/didChange"):
            return None
        if method == "textDocument/didOpen":
            doc = params.get("textDocument") or {}
            self.documents[doc.get("uri")] = doc.get("text") or ""
            self.review(doc.get("uri"))
            return None
        if method == "textDocument/didSave":
            doc = params.get("textDocument") or {}
            uri = doc.get("uri")
            if params.get("text") is not None:
                self.documents[uri] = params["text"]
            self.review(uri)
            return None
        if method == "textDocument/didClose":
            doc = params.get("textDocument") or {}
            self.documents.pop(doc.get("uri"), None)
            publish(doc.get("uri"), [])
            return None
        if request_id is not None:
            error(request_id, -32601, "unsupported method %r" % method)
        return None

    def review(self, uri):
        path = uri_to_path(uri or "")
        if path is None:
            return
        text = self.documents.get(uri)
        if text is None:
            try:
                with open(path, "r", encoding="utf-8",
                          errors="replace") as fh:
                    text = fh.read()
            except OSError as exc:
                log("cannot read %s: %s" % (path, exc))
                return
        diagnostics, reason = review_diagnostics(path, text, "lint")
        if reason:
            log("%s: %s" % (path, reason))
        publish(uri, diagnostics)


def main():
    session = Session()
    stream = sys.stdin.buffer
    while True:
        message = read_message(stream)
        if message is None:
            return 0 if session.shutdown else 1
        if isinstance(message, list):
            for one in message:
                code = session.handle(one)
                if code is not None:
                    return code
            continue
        code = session.handle(message)
        if code is not None:
            return code


if __name__ == "__main__":
    sys.exit(main())
