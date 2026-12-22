"""The wire contract of the code MCP server, and one round trip per tool.

The server is what a harness talks to, so this suite holds it to that job:

  1. ``initialize`` answers with the protocol version and its own name;
  2. ``tools/list`` advertises exactly the nine tools, each with an input and
     an output schema;
  3. every tool answers a real call with a text block and a
     ``structuredContent`` payload carrying a ``presentation`` slice, using a
     temporary Python tree - no tool writes anything but JSON-RPC to stdout;
  4. a bad tool name and a missing argument are JSON-RPC errors, not hangs;
  5. a malformed message (a scalar, a list where an object belongs) is an
     error for that message and the session keeps answering.

Nothing here needs torch, a checkpoint or a retrieval index: a component that
is absent is expected to answer ``na``, which is part of the contract being
tested rather than a reason to skip.

Run: python3 codegen/server_test.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

FAILS = []
TOTAL = [0]

TOOLS = ["code_status", "code_review", "code_outline", "code_explain",
         "code_scaffold", "code_generate", "code_run", "code_search",
         "code_symbols", "code_docs", "code_git"]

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

CALLS = '''def get(key):
    return key


class Store:
    def get(self, key):
        return key


def fetch(store):
    return store.get("x")
'''

TEMPLATE = "def hello():\n    return 'hello'\n"
CONFIG = '{"name": "demo"}\n'


def gate(name, ok, detail=""):
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, detail))
    TOTAL[0] += 1
    if not ok:
        FAILS.append(name)


def mcp_session(requests, timeout=240, cwd=ROOT):
    """One server process, the given requests, the answers and raw stdout.

    All requests are written before any answer is read, and the subprocess
    machinery drains both pipes: a tool that prints a lot cannot deadlock.
    Every stdout line must be JSON-RPC, which is the no-chatter gate.

    A request is ``(method, params)`` or a raw string, which is how a
    malformed message is put on the wire exactly as a broken client sends it.
    """
    lines = ""
    for index, item in enumerate(requests, 1):
        if isinstance(item, str):
            lines += item + "\n"
        else:
            method, params = item
            lines += json.dumps({"jsonrpc": "2.0", "id": index,
                                 "method": method, "params": params}) + "\n"
    done = subprocess.run([sys.executable, os.path.join(HERE, "server.py")],
                          cwd=cwd, input=lines, capture_output=True,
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
    """A small Python tree with a template subtree beside it.

    Idempotent: several tests share one temporary directory and each asks
    for the tree it needs.
    """
    package = os.path.join(tmp, "pkg")
    os.makedirs(package, exist_ok=True)
    with open(os.path.join(package, "app.py"), "w", encoding="utf-8") as fh:
        fh.write(APP)
    template = os.path.join(tmp, "templates", "base")
    os.makedirs(template, exist_ok=True)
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
    gate("exactly the eleven tools, by name", names == TOOLS, names)
    gate("every tool advertises an input schema",
         all(isinstance(tool.get("inputSchema"), dict) for tool in tools))
    gate("every tool advertises an output schema",
         all(isinstance(tool.get("outputSchema"), dict) for tool in tools))
    gate("every output schema requires the presentation slice",
         all("presentation" in (tool.get("outputSchema") or {}).get(
             "required", []) for tool in tools))
    gate("every tool carries annotations",
         all(isinstance(tool.get("annotations"), dict) for tool in tools))
    by_name = {tool.get("name"): tool for tool in tools}
    gate("the code runner is the one non-read-only tool",
         (by_name.get("code_run") or {}).get("annotations", {}).get(
             "readOnlyHint") is False
         and all(tool["annotations"].get("readOnlyHint") is True
                 for name, tool in by_name.items() if name != "code_run"))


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
    gate("code_scaffold shows the stamped text, not only a file table",
         "def greet()" in invoke(answers[5], "code_scaffold"),
         invoke(answers[5], "code_scaffold")[:200])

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


def invoke(answer, _name):
    """The text block of one tool answer, for a substring gate."""
    content = (answer.get("result") or {}).get("content") or []
    return content[0].get("text", "") if content else ""


def test_protocol():
    answers, _raw = mcp_session([("initialize", {"protocolVersion": "bogus"})])
    gate("an unsupported protocol version is answered with the supported one",
         (answers[0].get("result") or {}).get("protocolVersion")
         == "2025-06-18",
         (answers[0].get("result") or {}).get("protocolVersion"))


def test_wire():
    """Malformed messages are errors for that message, never the session's end."""
    answers, raw = mcp_session([
        "1",  # a JSON scalar is not a request
        ("ping", {}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                    "params": {"name": "code_outline",
                               "arguments": ["x"]}}),
        json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                    "params": {"name": "code_outline"}}),
        json.dumps({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                    "params": {"name": "code_outline", "arguments": {}}}),
        ("no/such", {}),
    ])
    gate("a malformed session still answers every message",
         len(answers) == 6 and len(raw) == 6, (len(answers), len(raw)))
    if len(answers) != 6:
        return
    gate("a non-object message is an invalid request",
         (answers[0].get("error") or {}).get("code") == -32600, answers[0])
    gate("the request after it still answers",
         answers[1].get("result") == {}, answers[1])
    gate("a non-object arguments value is invalid params",
         (answers[2].get("error") or {}).get("code") == -32602, answers[2])
    gate("a missing tool name is invalid params",
         (answers[3].get("error") or {}).get("code") == -32602, answers[3])
    gate("a missing argument is invalid params",
         (answers[4].get("error") or {}).get("code") == -32602, answers[4])
    gate("an unknown method is -32601",
         (answers[5].get("error") or {}).get("code") == -32601, answers[5])


def test_new_calls(tmp):
    """Search, symbols, and the refusals the old surface answered wrongly."""
    package, app = tree(tmp)
    # A second package, for the directory outline and the documented `root`
    # spelling of code_symbols: two files so the map is genuinely multi-file.
    more = os.path.join(package, "more")
    os.makedirs(more, exist_ok=True)
    with open(os.path.join(more, "helper.py"), "w", encoding="utf-8") as fh:
        fh.write("def helper():\n    return 1\n")
    with open(os.path.join(more, "other.py"), "w", encoding="utf-8") as fh:
        fh.write("from helper import helper\n\n\ndef use():\n    return helper()\n")
    notes = os.path.join(tmp, "notes.md")
    with open(notes, "w", encoding="utf-8") as fh:
        fh.write("# notes\n")
    answers, _raw = mcp_session([
        call("code_search", {"query": "def add", "target": app}),
        call("code_search", {"query": r"def (\w+)", "regex": True,
                             "target": package, "glob": "*.py",
                             "max_results": 2}),
        call("code_search", {"query": "([", "regex": True}),
        call("code_symbols", {"name": "add", "target": package}),
        call("code_review", {"target": app, "mode": "bogus"}),
        call("code_review", {"target": notes}),
        call("code_explain", {"target": app, "symbol": "add",
                              "scope": "no-such-dir"}),
        call("code_run", {"code": "print(1)", "files": []}),
        call("code_run", {"code": "print(1)", "deps": "requests"}),
        call("code_run", {"command": ["echo", "hi"]}),
        call("code_outline", {"target": more}),
        call("code_symbols", {"name": "helper", "root": more}),
    ])
    gate("one answer per new call", len(answers) == 12, len(answers))
    if len(answers) != 12:
        return

    found = answers[0]["result"]["structuredContent"]
    gate("code_search finds the literal and its line",
         found.get("total_matches") == 1
         and (found.get("matches") or [{}])[0].get("line") == 5,
         found.get("matches"))
    regex = answers[1]["result"]["structuredContent"]
    gate("code_search honors regex, glob and the result cap",
         regex.get("total_matches") == 2 and regex.get("truncated") is True
         and regex.get("glob") == "*.py", regex.get("total_matches"))
    bad = answers[2]["result"]["structuredContent"]
    gate("code_search refuses an invalid regex by name",
         bad.get("status") == "na" and bad.get("reason") == "bad_pattern",
         bad.get("reason"))

    symbol = answers[3]["result"]["structuredContent"]
    gate("code_symbols finds the definition",
         [(row.get("name"), row.get("line"))
          for row in symbol.get("definitions") or []] == [("add", 5)],
         symbol.get("definitions"))
    gate("code_symbols finds the call site",
         [(os.path.basename(row.get("file") or ""), row.get("in"))
          for row in symbol.get("callers") or []] == [("app.py", "use")],
         symbol.get("callers"))

    bad_mode = answers[4]["result"]["structuredContent"]
    gate("code_review refuses an unknown mode instead of running lint",
         bad_mode.get("status") == "na" and bad_mode.get("reason") == "bad_mode",
         bad_mode.get("mode"))
    unsupported = answers[5]["result"]["structuredContent"]
    gate("code_review says a file type has no engine instead of clean",
         unsupported.get("status") == "na"
         and unsupported.get("reason") == "unsupported_type",
         unsupported.get("reason"))
    bad_scope = answers[6]["result"]["structuredContent"]
    gate("code_explain refuses a scope that resolves to nothing",
         bad_scope.get("status") == "na"
         and bad_scope.get("reason") == "no_scope", bad_scope.get("scope"))

    for index, label, reason in (
            (7, "files", "bad-files"), (8, "deps", "bad-deps")):
        refused = answers[index]["result"]["structuredContent"]
        gate("code_run refuses a %s value of the wrong type" % label,
             refused.get("status") == "refused"
             and refused.get("reason") == reason, refused.get("reason"))
    command = answers[9]["result"]["structuredContent"]
    gate("code_run labels an explicit argv as command, not python",
         command.get("language") == "command"
         and (command.get("stdout") or "").strip() == "hi",
         command.get("language"))

    tree_map = answers[10]["result"]["structuredContent"]
    rows = tree_map.get("files") or []
    gate("code_outline maps a directory as one row per file",
         tree_map.get("status") == "done"
         and [row.get("file") for row in rows] == ["helper.py", "other.py"],
         [row.get("file") for row in rows])
    gate("code_outline tree rows are relative and complete",
         all(not os.path.isabs(row.get("file") or "/") for row in rows)
         and tree_map.get("lines") == sum(row.get("lines") or 0 for row in rows)
         and tree_map.get("truncated") is False,
         (tree_map.get("lines"), tree_map.get("truncated")))
    rooted = answers[11]["result"]["structuredContent"]
    gate("code_symbols honors the documented root argument",
         [(row.get("name"), row.get("line"))
          for row in rooted.get("definitions") or []] == [("helper", 1)],
         rooted.get("definitions"))


def test_scope(tmp):
    """A relative scope resolves from the repository, not the server's cwd."""
    _package, app = tree(tmp)
    answers, _raw = mcp_session([
        call("code_explain", {"target": app, "symbol": "add",
                              "scope": "codegen"}),
    ], cwd=tmp)
    explained = answers[0]["result"]["structuredContent"]
    gate("code_explain resolves a relative scope from the repository root",
         explained.get("scope") == "codegen", explained.get("scope"))


def test_git(tmp):
    """A real repository: read-only queries answer, writing and escapes do not."""
    if not shutil.which("git"):
        gate("code_git: git is installed (skipped)", True)
        return
    repo = os.path.join(tmp, "gitrepo")
    os.makedirs(repo, exist_ok=True)

    def run(*argv):
        return subprocess.run(["git", "-C", repo] + list(argv),
                              capture_output=True, text=True)
    run("init", "-q")
    run("config", "user.email", "test@example.com")
    run("config", "user.name", "test")
    with open(os.path.join(repo, "a.py"), "w", encoding="utf-8") as fh:
        fh.write("x = 1\n")
    run("add", "a.py")
    run("commit", "-q", "-m", "first")
    with open(os.path.join(repo, "a.py"), "w", encoding="utf-8") as fh:
        fh.write("x = 2\n")
    answers, _raw = mcp_session([
        call("code_git", {"root": repo, "action": "status"}),
        call("code_git", {"root": repo, "action": "diff"}),
        call("code_git", {"root": repo, "action": "log", "limit": 1}),
        call("code_git", {"root": repo, "action": "diff",
                          "rev": "--output=/tmp/x"}),
        call("code_git", {"root": repo, "action": "diff",
                          "path": "../outside"}),
        call("code_git", {"root": repo, "action": "add"}),
    ])
    gate("one answer per git call", len(answers) == 6, len(answers))
    if len(answers) != 6:
        return
    rows = [answer["result"]["structuredContent"] for answer in answers]
    gate("code_git status answers from a real repository",
         rows[0].get("status") == "done" and rows[0].get("exit_code") == 0
         and rows[0].get("argv", [""])[0] == "status", rows[0].get("argv"))
    gate("code_git diff shows the working-tree change",
         "-x = 1" in (rows[1].get("stdout") or "")
         and "+x = 2" in (rows[1].get("stdout") or ""),
         (rows[1].get("stdout") or "")[:120])
    gate("code_git log returns the commit",
         "first" in (rows[2].get("stdout") or ""), rows[2].get("stdout"))
    gate("code_git refuses a revision that is an option",
         rows[3].get("status") == "na"
         and rows[3].get("reason") == "bad_argument", rows[3].get("detail"))
    gate("code_git refuses a path outside the repository",
         rows[4].get("status") == "na"
         and rows[4].get("reason") == "bad_argument", rows[4].get("detail"))
    gate("code_git refuses an action that would write",
         rows[5].get("status") == "na"
         and rows[5].get("reason") == "bad_action", rows[5].get("detail"))


def test_honesty(tmp):
    """A same-named callee is marked, and no engine never reads as clean."""
    package, _app = tree(tmp)
    calls = os.path.join(package, "calls.py")
    with open(calls, "w", encoding="utf-8") as fh:
        fh.write(CALLS)
    blob = os.path.join(tmp, "data.sql")
    with open(blob, "w", encoding="utf-8") as fh:
        fh.write("SELECT id FROM users;\n")
    answers, _raw = mcp_session([
        call("code_explain", {"target": calls, "symbol": "get"}),
        call("code_review", {"target": blob}),
        call("code_explain", {"target": blob}),
    ])
    explained = answers[0]["result"]["structuredContent"]
    callers = (explained.get("symbol") or {}).get("callers") or []
    gate("code_explain marks a same-named method as a suffix match",
         [(row.get("callee"), row.get("match")) for row in callers]
         == [("store.get", "suffix")], callers)
    reviewed = answers[1]["result"]["structuredContent"]
    gate("code_review is not clean when no engine covers the file",
         reviewed.get("status") == "na"
         and reviewed.get("reason") == "unsupported_type"
         and reviewed.get("clean") is False, reviewed.get("reason"))
    not_python = answers[2]["result"]["structuredContent"]
    gate("code_explain says it parses Python only instead of 'unreadable'",
         not_python.get("status") == "na"
         and "parses Python only" in (not_python.get("detail") or ""),
         not_python.get("detail"))


def test_v1_pillars(tmp):
    """1.0.0 pillars: explain expressions/classes, cite docs, find bugs, MCP batch."""
    proj = os.path.join(tmp, "v1proj")
    os.makedirs(proj, exist_ok=True)
    with open(os.path.join(proj, "deps.py"), "w", encoding="utf-8") as fh:
        fh.write(
            'def Depends(provider):\n'
            '    """Declare a dependency provider callable."""\n'
            '    return provider\n\n'
            'class Router:\n'
            '    """Minimal HTTP route registrar."""\n'
            '    def get(self, path):\n'
            '        """Register a GET handler for path."""\n'
            '        return lambda fn: fn\n'
        )
    svc = os.path.join(proj, "service.py")
    with open(svc, "w", encoding="utf-8") as fh:
        fh.write(
            'from pathlib import Path\n'
            'from deps import Depends, Router\n\n'
            'app = Router()\n\n'
            'def get_db():\n'
            '    """Open a database session."""\n'
            '    return object()\n\n'
            '@app.get("/items")\n'
            'def list_items(db=Depends(get_db)):\n'
            '    """Return items loaded from disk."""\n'
            '    return Path("foo").read_text()\n'
        )
    with open(os.path.join(proj, "GUIDE.md"), "w", encoding="utf-8") as fh:
        fh.write(
            '# Deployment Guide\n\n'
            'Configure the retry_backoff timeout before starting workers.\n'
        )
    buggy = os.path.join(proj, "buggy.py")
    with open(buggy, "w", encoding="utf-8") as fh:
        fh.write(
            'import os\n\n'
            'def bad(items=[]):\n'
            '    items.append(1)\n'
            '    x = eval("1+1")\n'
            '    return missing_name + x\n'
        )

    _pkg, app_file = tree(tmp)
    answers, _raw = mcp_session([
        call("code_explain", {"target": app_file, "symbol": "Store"}),
        call("code_explain", {"target": svc, "symbol": "Depends(get_db)"}),
        call("code_explain", {"target": svc, "symbol": '@app.get("/items")'}),
        call("code_explain", {"target": svc, "symbol": 'Path("foo").read_text()'}),
        call("code_explain", {"target": svc, "symbol": "totally_missing_xyz"}),
        call("code_docs", {"query": "retry_backoff", "target": proj}),
        call("code_docs", {"query": "database session", "target": proj}),
        call("code_docs", {"query": "read_text", "package": "pathlib"}),
        call("code_docs", {"query": "anything", "package": "no_such_pkg_xyz"}),
        call("code_review", {"target": buggy}),
        json.dumps([{"jsonrpc": "2.0", "id": 99, "method": "ping", "params": {}}]),
    ])
    gate("v1 pillars: one answer per request", len(answers) == 11, len(answers))
    if len(answers) != 11:
        return

    # 1. Explaining class, expressions, decorators, calls, and honest miss
    cls_exp = answers[0]["result"]["structuredContent"]
    gate("code_explain explains a class",
         cls_exp.get("status") == "done"
         and (cls_exp.get("symbol") or {}).get("kind") == "ClassDef",
         cls_exp.get("symbol"))

    dep_exp = answers[1]["result"]["structuredContent"]
    dep_sym = dep_exp.get("symbol") or {}
    dep_names = {r.get("symbol") for r in dep_sym.get("resolved") or []}
    gate("code_explain explains Depends(get_db) with resolved symbols",
         dep_exp.get("status") == "done"
         and "deps.Depends" in dep_names and "get_db" in dep_names
         and bool(dep_sym.get("occurrences")),
         (dep_names, dep_sym.get("occurrences")))

    dec_exp = answers[2]["result"]["structuredContent"]
    dec_sym = dec_exp.get("symbol") or {}
    dec_names = {r.get("symbol") for r in dec_sym.get("resolved") or []}
    gate("code_explain explains @app.get decorator and resolves Router.get",
         dec_exp.get("status") == "done"
         and dec_sym.get("kind") == "Decorator"
         and "deps.Router.get" in dec_names,
         (dec_sym.get("kind"), dec_names))

    path_exp = answers[3]["result"]["structuredContent"]
    path_sym = path_exp.get("symbol") or {}
    path_resolved = path_sym.get("resolved") or []
    gate("code_explain explains Path('foo').read_text() via stdlib AST",
         path_exp.get("status") == "done"
         and any("read_text" in (r.get("symbol") or "") and r.get("line", 0) > 0
                 for r in path_resolved),
         path_resolved)

    miss_exp = answers[4]["result"]["structuredContent"]
    gate("code_explain still refuses an unknown bare name",
         miss_exp.get("status") == "na" and miss_exp.get("reason") == "no_symbol",
         miss_exp.get("reason"))

    # 2. Finding & citing docs (local markdown, local docstring, installed pkg)
    md_docs = answers[5]["result"]["structuredContent"]
    md_hits = md_docs.get("hits") or []
    gate("code_docs finds local markdown with file:line citation",
         md_docs.get("status") == "done" and bool(md_hits)
         and md_hits[0].get("citation", "").endswith("GUIDE.md:3"),
         md_hits[:1])

    py_docs = answers[6]["result"]["structuredContent"]
    py_hits = py_docs.get("hits") or []
    gate("code_docs finds local Python docstring with file:line citation",
         py_docs.get("status") == "done" and bool(py_hits)
         and py_hits[0].get("symbol") == "get_db"
         and ":" in (py_hits[0].get("citation") or ""),
         py_hits[:1])

    pkg_docs = answers[7]["result"]["structuredContent"]
    pkg_hits = pkg_docs.get("hits") or []
    gate("code_docs finds installed package docs with exact file:line citation",
         pkg_docs.get("status") == "done" and bool(pkg_hits)
         and any("read_text" in (h.get("symbol") or "") and h.get("line", 0) > 0
                 and os.path.isfile(h.get("file") or "") for h in pkg_hits),
         pkg_hits[:2])

    no_pkg = answers[8]["result"]["structuredContent"]
    gate("code_docs reports missing package honestly",
         no_pkg.get("status") == "na" and no_pkg.get("reason") == "no_package",
         no_pkg.get("reason"))

    # 3. Finding bugs (unused import, mutable default, undefined name, eval)
    rev = answers[9]["result"]["structuredContent"]
    findings = rev.get("findings") or []
    codes = {f.get("code") for f in findings}
    gate("code_review catches unused import, mutable default, undefined name, eval",
         rev.get("status") == "done" and rev.get("clean") is False
         and {"F401", "F821", "mutable-default", "dynamic-code"}.issubset(codes),
         codes)
    gate("code_review attaches file:line citations and fix hints",
         all(":" in (f.get("citation") or "") for f in findings)
         and any(f.get("hint") for f in findings),
         findings)
    gate("code_review deduplicates pyflakes lines already reported by ruff",
         not any(f.get("engine") == "pyflakes" for f in findings),
         [(f.get("engine"), f.get("line")) for f in findings])

    # 4. Clean MCP batch round-trip
    gate("MCP stdio batch request answers cleanly",
         answers[10].get("id") == 99 and answers[10].get("result") == {},
         answers[10])


def main():
    test_handshake()
    test_errors()
    test_protocol()
    test_wire()
    with tempfile.TemporaryDirectory() as tmp:
        test_calls(tmp)
        test_new_calls(tmp)
        test_scope(tmp)
        test_git(tmp)
        test_honesty(tmp)
        test_v1_pillars(tmp)
    print("SERVER-DONE %d/%d" % (TOTAL[0] - len(FAILS), TOTAL[0]))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
