"""The HTTP transport's contract, including the parts that keep it safe.

  1. initialize/tools/list/one tool call round trip over POST /mcp;
  2. a notification is 202, a batch answers its requests, an unknown method
     is -32601 and bad JSON is -32700;
  3. code_run is refused unless --allow-exec was given;
  4. the guards: bearer token, Host allowlist, Origin allowlist, body cap,
     JSON content type, and no GET/SSE on /mcp;
  5. a non-loopback bind without a token is refused at construction.

Run: python3 codegen/http_server_test.py
"""
import contextlib
import http.client
import json
import os
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "model"))

import http_server  # noqa: E402

FAILS = []
TOTAL = [0]


def gate(name, ok, detail=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, detail))
    TOTAL[0] += 1
    if not ok:
        FAILS.append(name)


@contextlib.contextmanager
def running(**kwargs):
    httpd = http_server.make_server("127.0.0.1", 0, **kwargs)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(5)


def call(httpd, method="POST", path="/mcp", body=None, headers=None, raw=None):
    conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1],
                                      timeout=120)
    sent = dict(headers or {})
    data = raw
    if body is not None:
        data = json.dumps(body).encode()
        sent.setdefault("Content-Type", "application/json")
    conn.request(method, path, body=data, headers=sent)
    response = conn.getresponse()
    payload = response.read()
    status, reply_headers = response.status, dict(response.getheaders())
    conn.close()
    parsed = json.loads(payload) if payload else None
    return status, reply_headers, parsed


def rpc(request_id, method, params=None):
    message = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    return message


def test_handshake():
    with running() as httpd:
        status, _, reply = call(httpd, body=rpc(1, "initialize", {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"}}))
        gate("initialize is 200", status == 200, status)
        gate("initialize names the server",
             ((reply or {}).get("result") or {}).get("serverInfo", {}).get(
                 "name") == "rebar-code", reply)

        status, _, reply = call(httpd, body=rpc(2, "tools/list"))
        names = [tool["name"] for tool in
                 ((reply or {}).get("result") or {}).get("tools") or []]
        gate("tools/list is 200", status == 200, status)
        gate("tools/list has the eleven tools", len(names) == 11, names)
        gate("tools/list includes code_run", "code_run" in names)

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "app.py")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("def add(a, b):\n    return a + b\n")
            status, _, reply = call(httpd, body=rpc(3, "tools/call", {
                "name": "code_outline", "arguments": {"target": path}}))
        result = (reply or {}).get("result") or {}
        gate("a tool call is 200", status == 200, status)
        gate("a tool call carries structuredContent",
             (result.get("structuredContent") or {}).get("status") == "done",
             result.get("content"))

        status, _, reply = call(httpd, body=rpc(4, "no/such/method"))
        gate("an unknown method is -32601",
             ((reply or {}).get("error") or {}).get("code") == -32601, reply)


def test_messages():
    with running() as httpd:
        status, _, reply = call(httpd, body={
            "jsonrpc": "2.0", "method": "notifications/initialized"})
        gate("a notification is 202", status == 202, status)
        gate("a notification has no body", reply is None, reply)

        status, _, reply = call(httpd, body=[
            rpc(1, "initialize", {"protocolVersion": "2025-06-18"}),
            {"jsonrpc": "2.0", "method": "notifications/initialized"}])
        gate("a batch is 200", status == 200, status)
        gate("a batch answers only the request",
             isinstance(reply, list) and len(reply) == 1, reply)

        status, _, reply = call(httpd, raw=b"{not json",
                                headers={"Content-Type": "application/json"})
        gate("bad JSON is 400", status == 400, status)
        gate("bad JSON is -32700",
             isinstance((reply or {}).get("error"), dict)
             and reply["error"].get("code") == -32700, reply)

        status, _, _ = call(httpd, path="/mcp", method="GET")
        gate("GET /mcp is 405", status == 405, status)
        status, headers, _ = call(httpd, path="/mcp", method="GET")
        gate("GET /mcp says POST only", headers.get("Allow") == "POST",
             headers)


def test_exec_gate():
    call_run = rpc(1, "tools/call", {"name": "code_run",
                                    "arguments": {"code": "print(1)"}})
    with running() as httpd:
        status, _, reply = call(httpd, body=call_run)
        result = (reply or {}).get("result") or {}
        gate("code_run is refused by default", result.get("isError") is True,
             result)
        gate("the refusal says why",
             "--allow-exec" in json.dumps(result.get("content") or []))
    with running(allow_exec=True) as httpd:
        status, _, reply = call(httpd, body=call_run)
        payload = ((reply or {}).get("result") or {}).get(
            "structuredContent") or {}
        gate("code_run runs with --allow-exec",
             payload.get("exit_code") == 0 and "1" in (payload.get("stdout") or ""),
             payload.get("stderr"))


def test_guards():
    with running(token="s3cret") as httpd:
        status, headers, _ = call(httpd, body=rpc(1, "tools/list"))
        gate("no token is 401", status == 401, status)
        gate("401 asks for a bearer token",
             "Bearer" in (headers.get("WWW-Authenticate") or ""), headers)
        status, _, _ = call(httpd, body=rpc(1, "tools/list"),
                           headers={"Authorization": "Bearer wrong"})
        gate("a wrong token is 401", status == 401, status)
        status, _, reply = call(httpd, body=rpc(1, "tools/list"),
                                headers={"Authorization": "Bearer s3cret"})
        gate("the right token is 200", status == 200, status)

    with running() as httpd:
        status, _, _ = call(httpd, body=rpc(1, "tools/list"),
                           headers={"Host": "evil.example"})
        gate("a rebinding Host is 403", status == 403, status)
        status, _, _ = call(httpd, body=rpc(1, "tools/list"),
                           headers={"Origin": "https://evil.example"})
        gate("a strange Origin is 403", status == 403, status)

    with running(allowed_origins=["http://localhost:3000"]) as httpd:
        status, _, _ = call(httpd, body=rpc(1, "tools/list"),
                           headers={"Origin": "http://localhost:3000"})
        gate("an allowed Origin is 200", status == 200, status)

    with running() as httpd:
        status, _, _ = call(httpd, body=rpc(1, "tools/list"),
                           headers={"Content-Type": "text/plain"})
        gate("a non-JSON content type is 415", status == 415, status)

        conn = http.client.HTTPConnection("127.0.0.1",
                                          httpd.server_address[1], timeout=30)
        conn.putrequest("POST", "/mcp")
        conn.putheader("Host", "127.0.0.1:%d" % httpd.server_address[1])
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(http_server.MAX_BODY + 1))
        conn.endheaders()
        conn.send(b"{")
        response = conn.getresponse()
        gate("an oversized body is 413", response.status == 413, response.status)
        response.read()
        conn.close()


def test_bind_policy():
    try:
        http_server.make_server("0.0.0.0", 0)
    except ValueError as exc:
        gate("a public bind without a token is refused",
             "token" in str(exc), exc)
    else:
        gate("a public bind without a token is refused", False, "allowed")


def main():
    test_handshake()
    test_messages()
    test_exec_gate()
    test_guards()
    test_bind_policy()
    print("HTTP-DONE %d/%d" % (TOTAL[0] - len(FAILS), TOTAL[0]))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
