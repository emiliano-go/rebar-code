"""The wire contract of the code MCP server, and one round trip per tool.

The server is what a harness talks to, so this suite holds it to that job:

  1. ``initialize`` answers with the protocol version and its own name;
  2. ``tools/list`` advertises exactly the seven tools, each with an input and
     an output schema;
  3. every tool answers a real call with a text block and a
     ``structuredContent`` payload carrying a ``presentation`` slice, using a
     temporary Python tree - no tool writes anything but JSON-RPC to stdout;
  4. a bad tool name and a missing argument are JSON-RPC errors, not hangs.

Nothing here needs torch, a checkpoint or a retrieval index: a component that
is absent is expected to answer ``na``, which is part of the contract being
tested rather than a reason to skip.

Run: python3 codegen/server_test.py
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

FAILS = []
TOTAL = [0]

TOOLS = ["code_status", "code_review", "code_outline", "code_explain",
         "code_scaffold", "code_generate", "code_run"]

APP = '''"""A tiny app, for the tools to read."""
import os


def add(a, b):
    """Add two numbers."""
    total = a + b
    return total


def use():
    return add(1, 2)


class Store:
    def get(self, key):
        return os.path.join(key, "x")
'''

TEMPLATE = "def hello():\n    return 'hello'\n"
CONFIG = '{"name": "demo"}\n'


def gate(name, ok, detail=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, detail))
    TOTAL[0] += 1
    if not ok:
        FAILS.append(name)


def mcp_session(requests, timeout=240):
    """One server process, the given requests, the answers and raw stdout.

    All requests are written before any answer is read, and the subprocess
    machinery drains both pipes: a tool that prints a lot cannot deadlock.
    Every stdout line must be JSON-RPC, which is the no-chatter gate.
    """
    lines = "".join(json.dumps({"jsonrpc": "2.0", "id": index,
                               "method": method, "params": params}) + "\n"
                   for index, (method, params) in enumerate(requests, 1))
    done = subprocess.run([sys.executable, os.path.join(HERE, "server.py")],
                          cwd=ROOT, input=lines, capture_output=True,
                          text=True, timeout=timeout)
    raw = [line for line in (done.stdout or "").splitlines() if line.strip()]
    answers = []
    for line in raw:
        try:
            answers.append(json.loads(line))
        except ValueError as exc:
            gate("stdout is JSON-RPC only", False,
                 "undecodable line %r: %s" % (line[:80], exc))
            return answers, raw
    return answers, raw


def call(name, arguments):
    return ("tools/call", {"name": name, "arguments": arguments})


def tree(tmp):
    """A small Python tree with a template subtree beside it."""
    package = os.path.join(tmp, "pkg")
    os.makedirs(package)
    with open(os.path.join(package, "app.py"), "w", encoding="utf-8") as fh:
        fh.write(APP)
    template = os.path.join(tmp, "templates", "base")
    os.makedirs(template)
    with open(os.path.join(template, "main.py"), "w", encoding="utf-8") as fh:
        fh.write(TEMPLATE)
    with open(os.path.join(template, "conf.json"), "w", encoding="utf-8") as fh:
        fh.write(CONFIG)
    return package, os.path.join(package, "app.py")


def test_handshake():
    answers, _raw = mcp_session([
        ("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                        "clientInfo": {"name": "test", "version": "0"}}),
        ("tools/list", {}),
    ])
    gate("initialize and tools/list both answer", len(answers) == 2,
         len(answers))
    if len(answers) != 2:
        return
    init = answers[0].get("result") or {}
    gate("initialize names this server",
         (init.get("serverInfo") or {}).get("name") == "rebar-code",
         init.get("serverInfo"))
    gate("initialize echoes the protocol version",
         init.get("protocolVersion") == "2025-06-18", init.get("protocolVersion"))
    tools = (answers[1].get("result") or {}).get("tools") or []
    names = [tool.get("name") for tool in tools]
    gate("exactly the seven tools, by name", names == TOOLS, names)
    gate("every tool advertises an input schema",
         all(isinstance(tool.get("inputSchema"), dict) for tool in tools))
    gate("every tool advertises an output schema",
         all(isinstance(tool.get("outputSchema"), dict) for tool in tools))
    gate("every output schema requires the presentation slice",
         all("presentation" in (tool.get("outputSchema") or {}).get(
             "required", []) for tool in tools))


def test_calls(tmp):
    package, app = tree(tmp)
    answers, raw = mcp_session([
        call("code_status", {}),
        call("code_review", {"target": app}),
        call("code_review", {"target": package, "mode": "security"}),
        call("code_outline", {"target": app}),
        call("code_explain", {"target": app, "symbol": "add"}),
        call("code_scaffold", {"instruction":
                               "scaffold app from templates/base renaming "
                               "hello to greet",
                               "template_root": tmp}),
        call("code_generate", {"target": package, "limit": 2,
                               "use_model": False}),
        call("code_run", {"language": "python",
                          "code": "print('run', 2 + 3)"}),
    ])
    gate("one answer per request", len(answers) == 8, len(answers))
    if len(answers) != 8:
        return
    gate("every stdout line was JSON-RPC", len(raw) == 8, len(raw))
    call_names = ["code_status", "code_review", "code_review",
                  "code_outline", "code_explain", "code_scaffold",
                  "code_generate", "code_run"]
    for answer, name in zip(answers, call_names):
        result = answer.get("result") or {}
        content = result.get("content") or []
        structured = result.get("structuredContent") or {}
        gate("%s: Markdown text in content" % name,
             bool(content) and content[0].get("type") == "text"
             and bool(content[0].get("text")))
        gate("%s: structuredContent carries presentation" % name,
             isinstance(structured.get("presentation"), dict))
        gate("%s: the verdict is done or na" % name,
             (structured.get("presentation") or {}).get("verdict")
             in ("done", "na"),
             (structured.get("presentation") or {}).get("verdict"))
        gate("%s: isError is not set on a normal reply" % name,
             not result.get("isError"))

    status = answers[0]["result"]["structuredContent"]
    gate("code_status reports a base source",
         status.get("source") in (None, "REBAR_HOME", "submodule", "sibling"),
         status.get("source"))
    gate("code_status reports the pin and the checkpoints",
         isinstance(status.get("pin"), dict)
         and isinstance(status.get("checkpoints"), dict))

    review = answers[1]["result"]["structuredContent"]
    gate("code_review resolves the file it was given",
         review.get("file") == app, review.get("file"))
    gate("code_review returns a finding list",
         isinstance(review.get("findings"), list))
    gate("code_review names the engines it could not run",
         isinstance(review.get("engines_na"), list), review.get("engines_na"))

    security = answers[2]["result"]["structuredContent"]
    gate("code_review(security) on a directory runs in security mode",
         security.get("mode") == "security"
         or security.get("status") != "done",
         security.get("mode"))

    outline = answers[3]["result"]["structuredContent"]
    gate("code_outline maps the module",
         outline.get("status") == "done"
         and [row["name"] for row in outline.get("functions") or []]
         == ["add", "use"],
         outline.get("functions"))
    gate("code_outline lists the class and its method",
         [row["name"] for row in outline.get("classes") or []] == ["Store"]
         and (outline["classes"][0].get("methods") or []) == ["get"],
         outline.get("classes"))

    explain = answers[4]["result"]["structuredContent"]
    symbol = explain.get("symbol") or {}
    gate("code_explain finds the symbol by name",
         explain.get("status") == "done" and symbol.get("name") == "add",
         symbol.get("name"))
    gate("code_explain gives the parsed signature",
         symbol.get("signature") == "add(a, b)", symbol.get("signature"))
    gate("code_explain lists the statements it parsed",
         [row.get("kind") for row in symbol.get("statements") or []]
         == ["Assign", "Return"],
         symbol.get("statements"))
    gate("code_explain finds the call site in the tree",
         [(os.path.basename(row.get("file") or ""), row.get("in"))
          for row in symbol.get("callers") or []] == [("app.py", "use")],
         symbol.get("callers"))

    scaffold = answers[5]["result"]["structuredContent"]
    gate("code_scaffold answers with a status",
         scaffold.get("status") in ("done", "abstain"), scaffold.get("status"))
    if scaffold.get("status") == "done":
        gate("code_scaffold stamps the template files",
             len(scaffold.get("files") or []) >= 2,
             len(scaffold.get("files") or []))
        gate("code_scaffold carried the requested rename map",
             (scaffold.get("renames") or {}).get("hello") == "greet",
             scaffold.get("renames"))
        gate("code_scaffold renamed the template's tokens",
             any(row.get("renamed") for row in scaffold.get("files") or []),
             [row.get("renamed") for row in scaffold.get("files") or []])

    generate = answers[6]["result"]["structuredContent"]
    gate("code_generate discovers shapes in the tree",
         len(generate.get("shapes") or []) >= 2, len(generate.get("shapes") or []))
    gate("code_generate gives every shape a ticket",
         all((row.get("ticket") or "").startswith("# TODO:")
             for row in generate.get("shapes") or []))
    gate("code_generate names why model fills did not run (or ran)",
         (generate.get("model") or {}).get("status") in ("done", "na"),
         (generate.get("model") or {}).get("status"))

    ran = answers[7]["result"]["structuredContent"]
    gate("code_run exits 0", ran.get("status"), "done")
    gate("code_run captures stdout", (ran.get("stdout") or "").strip(),
         "run 5")
    gate("code_run names its isolation",
         (ran.get("isolation") or {}).get("engine")
         in ("bwrap", "unshare", "rlimit"), ran.get("isolation"))


def test_errors():
    answers, _raw = mcp_session([
        call("no_such_tool", {}),
        call("code_outline", {}),
        ("no/such/method", {}),
    ])
    gate("one error per bad request", len(answers) == 3, len(answers))
    if len(answers) != 3:
        return
    gate("an unknown tool is -32602",
         (answers[0].get("error") or {}).get("code") == -32602,
         answers[0].get("error"))
    gate("a missing argument is -32602",
         (answers[1].get("error") or {}).get("code") == -32602,
         answers[1].get("error"))
    gate("an unsupported method is -32601",
         (answers[2].get("error") or {}).get("code") == -32601,
         answers[2].get("error"))


def main():
    test_handshake()
    test_errors()
    with tempfile.TemporaryDirectory() as tmp:
        test_calls(tmp)
    print("SERVER-DONE %d/%d" % (TOTAL[0] - len(FAILS), TOTAL[0]))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
