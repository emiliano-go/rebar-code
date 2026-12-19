"""MCP over HTTP for the code tools, with the safety a socket needs.

stdio is the harness surface; this is the same JSON-RPC dispatch behind a
network socket, for an editor, a CI service or a remote checkout that cannot
spawn a process:

    python3 codegen/http_server.py                 # 127.0.0.1:8765
    python3 codegen/http_server.py --port 9000 --token "$REBAR_CODE_HTTP_TOKEN"

    POST /mcp      one JSON-RPC message or a batch; a notification gets 202
    GET  /healthz  liveness, and what this process will do
    GET  /mcp      405: this server has no server-initiated SSE stream

The defaults are the security design, not decoration:

  * loopback bind. A non-loopback host is refused unless a token is set;
  * optional bearer token (``--token`` or ``REBAR_CODE_HTTP_TOKEN``), compared
    in constant time;
  * Host header allowlist, so a DNS-rebinding page cannot reach the tools;
  * Origin allowlist (empty by default): a browser request is refused unless
    its origin was named with ``--allow-origin``;
  * ``code_run`` is disabled unless ``--allow-exec`` is given, because it is
    the one tool that executes code rather than reading it;
  * a 1 MiB body cap, JSON content type required, Content-Length required.

No TLS here: for anything but loopback put it behind a TLS reverse proxy and
keep the token on.
"""

import argparse
import hmac
import json
import os
import socket
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "model"))

import server  # noqa: E402

MAX_BODY = 1 << 20
LOOPBACK = {"127.0.0.1", "localhost", "::1", "[::1]"}


def is_loopback(host):
    return host in LOOPBACK or host.startswith("127.")


def host_name(header):
    """The name part of a Host header, without its port."""
    header = (header or "").strip()
    if header.startswith("["):          # [::1]:8765
        return header.split("]")[0] + "]"
    return header.rsplit(":", 1)[0] if ":" in header else header


def handler_class(token, allow_exec, origins, hosts, verbose=False):
    class Handler(BaseHTTPRequestHandler):
        server_version = "rebar-code-http/0.1"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            if verbose:
                sys.stderr.write("rebar-code-http: " + (fmt % args) + "\n")

        # --- plumbing ---

        def send_json(self, status, payload=None, headers=None):
            body = b"" if payload is None else json.dumps(payload).encode()
            self.send_response(status)
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            if payload is not None:
                self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if body:
                self.wfile.write(body)

        def path_only(self):
            return self.path.split("?", 1)[0]

        def reject(self, status, payload, headers=None):
            """Refuse before reading a body: close, or its bytes parse as a request."""
            sent = dict(headers or {})
            sent["Connection"] = "close"
            self.close_connection = True
            self.send_json(status, payload, sent)

        def host_ok(self):
            return host_name(self.headers.get("Host")) in hosts

        def origin_ok(self):
            origin = self.headers.get("Origin")
            return origin is None or origin in origins

        def auth_ok(self):
            if not token:
                return True
            got = self.headers.get("Authorization") or ""
            return hmac.compare_digest(got, "Bearer " + token)

        def refuse(self):
            """The checks every /mcp request passes before it is read."""
            if not self.host_ok():
                self.reject(403, {"error": "host not allowed"})
                return True
            if not self.origin_ok():
                self.reject(403, {"error": "origin not allowed"})
                return True
            if not self.auth_ok():
                self.reject(401, {"error": "bearer token required"},
                            {"WWW-Authenticate": "Bearer"})
                return True
            return False

        # --- routes ---

        def do_GET(self):
            path = self.path_only()
            if path == "/healthz":
                self.send_json(200, {
                    "ok": True,
                    "server": server.SERVER_INFO,
                    "tools": len(server.tool_specs()),
                    "exec": allow_exec,
                    "auth": bool(token),
                })
            elif path == "/mcp":
                self.send_json(405, {"error": "no SSE stream; POST JSON-RPC"},
                               {"Allow": "POST"})
            else:
                self.send_json(404, {"error": "not found"})

        def do_DELETE(self):
            if self.path_only() == "/mcp":
                self.send_json(405, {"error": "no session to delete"},
                               {"Allow": "POST"})
            else:
                self.send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path_only() != "/mcp":
                self.send_json(404, {"error": "not found"})
                return
            if self.refuse():
                return
            ctype = (self.headers.get("Content-Type") or "").split(";")[0]
            if ctype.strip() != "application/json":
                self.reject(415, {"error": "Content-Type must be "
                                            "application/json"})
                return
            length = self.headers.get("Content-Length")
            if length is None:
                self.reject(411, {"error": "Content-Length required"})
                return
            try:
                size = int(length)
            except ValueError:
                self.reject(400, {"error": "bad Content-Length"})
                return
            if size < 0 or size > MAX_BODY:
                self.reject(413, {"error": "body larger than %d bytes"
                                            % MAX_BODY})
                return
            raw = self.rfile.read(size)
            try:
                request = json.loads(raw)
            except ValueError:
                self.send_json(400, {"jsonrpc": "2.0", "id": None,
                                     "error": {"code": -32700,
                                               "message": "parse error"}})
                return
            if isinstance(request, list):
                answers = []
                for one in request:
                    if not isinstance(one, dict):
                        answers.append({"jsonrpc": "2.0", "id": None,
                                        "error": {"code": -32600,
                                                  "message": "invalid request"}})
                        continue
                    answer = self.one(one)
                    if answer is not None:
                        answers.append(answer)
                if not answers:
                    self.send_json(202)
                else:
                    self.send_json(200, answers)
                return
            if not isinstance(request, dict):
                self.send_json(400, {"jsonrpc": "2.0", "id": None,
                                     "error": {"code": -32600,
                                               "message": "invalid request"}})
                return
            answer = self.one(request)
            if answer is None:
                self.send_json(202)
            else:
                self.send_json(200, answer)

        def one(self, request):
            """Dispatch one message, with the exec gate in front of code_run."""
            if (not allow_exec and request.get("method") == "tools/call"
                    and (request.get("params") or {}).get("name") == "code_run"):
                return {"jsonrpc": "2.0", "id": request.get("id"),
                        "result": {"content": [
                            {"type": "text",
                             "text": "code_run is disabled over HTTP; start "
                                     "the server with --allow-exec"}],
                            "isError": True}}
            return server.dispatch(request)

    return Handler


def make_server(host="127.0.0.1", port=8765, token="", allow_exec=False,
                allowed_origins=(), allowed_hosts=(), verbose=False):
    """A configured server; ``port=0`` picks a free one (tests use that)."""
    if not is_loopback(host) and not token:
        raise ValueError("refusing a non-loopback bind without a token")
    hosts = set(LOOPBACK) | set(allowed_hosts)
    if host not in ("0.0.0.0", "::"):
        hosts.add(host)
    handler = handler_class(token, allow_exec, set(allowed_origins),
                            hosts, verbose)
    if ":" in host:
        class V6Server(ThreadingHTTPServer):
            address_family = socket.AF_INET6
            daemon_threads = True
        return V6Server((host, port), handler)
    httpd = ThreadingHTTPServer((host, port), handler)
    httpd.daemon_threads = True
    return httpd


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="rebar-code-http",
        description="Serve the code tools over MCP JSON-RPC on HTTP.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--token", default=os.environ.get(
        "REBAR_CODE_HTTP_TOKEN", ""))
    parser.add_argument("--allow-exec", action="store_true",
                        help="enable code_run (it executes code)")
    parser.add_argument("--allow-origin", action="append", default=[],
                        metavar="ORIGIN")
    parser.add_argument("--allow-host", action="append", default=[],
                        metavar="HOST")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    try:
        httpd = make_server(args.host, args.port, args.token, args.allow_exec,
                            args.allow_origin, args.allow_host, args.verbose)
    except (ValueError, OSError) as exc:
        sys.stderr.write("rebar-code-http: %s\n" % exc)
        return 2
    host, port = httpd.server_address[:2]
    print("rebar-code-http: http://%s:%s/mcp (%d tools, auth %s, exec %s)"
          % (host, port, len(server.tool_specs()),
             "token" if args.token else "none",
             "on" if args.allow_exec else "off"), flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
