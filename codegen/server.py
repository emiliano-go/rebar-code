"""The code model as an MCP server, over stdio.

A harness acts on tools, so this process gives a session the code branch's
verbs instead of asking a person to remember CLI flags:

    code_status     what is installed, which base checkout, and is it the pin
    code_review     lint or security review of a file or a whole tree
    code_outline    a module's structure as the parser sees it
    code_explain    one file, and one symbol in it, as parsed facts
    code_scaffold   stamp a template tree with one shared rename map (CEGIS)
    code_generate   discover shapes, derive slots, fill them with the model
    code_run        run a snippet, test or build in a bounded sandbox
    code_search     text or regex matches across a file or a tree
    code_symbols    where a name is defined and where it is called
    code_docs       search & cite local docs, docstrings, and installed packages
    code_git        read-only status, diff, log and show

Every tool is backed by real code: ``model/rebar_paths.py`` resolves the base
checkout, the base's own ``tool_system/rebar_code.py`` does review, outline
and scaffold, ``codegen/shapegen.py`` does shape discovery and grading, and
``codegen/codeinspect.py`` is the AST inspection behind explain. Nothing here
writes a sentence about a concept it did not parse.

A reply is a short Markdown summary, because the reader is a model talking to
a person: the text states what happened and what was missing, and the same
fields travel in ``structuredContent`` for a client that wants them as data.
A component that is absent (a linter, torch, a checkpoint, the base tool
sources) is answered as ``na`` with the reason, never as a guess.

Transport is newline-delimited JSON-RPC on stdin and stdout, the stdio
transport MCP clients speak. One JSON object per line and nothing else on
stdout: a stray print corrupts the stream, so human text goes to stderr.
"""

import json
import os
import shutil
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "model"))

# The base runs pyflakes through this interpreter when it is named. This
# process already is the checkout's interpreter, so name it: a venv that was
# not activated would otherwise hide its own pyflakes from code_review.
os.environ.setdefault("REBAR_VERIFY_PYTHON", sys.executable)
# The base finds ruff and node by name, so this interpreter's bin/ must win
# over an unactivated venv or a stale shim that cannot start.
_BIN = os.path.dirname(sys.executable)
if _BIN and _BIN not in os.environ.get("PATH", "").split(os.pathsep):
    os.environ["PATH"] = _BIN + os.pathsep + os.environ.get("PATH", "")

import codeinspect  # noqa: E402
import proc  # noqa: E402
import rebar_paths  # noqa: E402
import runner  # noqa: E402

SERVER_INFO = {"name": "rebar-code", "version": "1.0.0"}
PROTOCOL_VERSION = "2025-06-18"
#: Versions this server answers in the same wire shape. A client that asks for
#: anything else is answered with the latest one it supports, as the MCP
#: lifecycle requires, instead of an echo the client cannot rely on.
SUPPORTED_PROTOCOLS = (PROTOCOL_VERSION,)


def log(message):
    """Human text, on stderr, so the JSON-RPC stream stays clean."""
    sys.stderr.write("rebar-code: %s\n" % message)
    sys.stderr.flush()


#: The result shape each tool promises, per tool rather than "an object".
#:
#: ``required`` is what a reply always has, so a client can rely on the key
#: rather than testing for it. ``presentation`` is required everywhere because
#: it is the one promise worth making strictly: every reply carries the slice a
#: call row draws. ``additionalProperties`` stays open: tightening it would
#: turn a new field into a broken tool.
OUTPUT_SCHEMAS = {
    "code_status": {
        "type": "object",
        "required": ["status", "ready", "source", "pin", "presentation"],
        "properties": {
            "status": {"type": "string"},
            "ready": {"type": "boolean"},
            "source": {"oneOf": [{"type": "string"}, {"type": "null"}]},
            "base": {"oneOf": [{"type": "string"}, {"type": "null"}]},
            "base_pin": {"type": "string"},
            "gitlink": {"type": "string"},
            "checkout_head": {"type": "string"},
            "pin": {"type": "object"},
            "skipped": {"type": "array", "items": {"type": "string"}},
            "checkpoints": {"type": "object"},
            "tools": {"type": "object"},
            "torch": {"type": "string"},
            "lint": {"type": "object"},
            "runtimes": {"type": "object"},
            "presentation": {"type": "object"},
        },
    },
    "code_review": {
        "type": "object",
        "required": ["status", "presentation"],
        "properties": {
            "status": {"type": "string"},
            "tool": {"type": "string"},
            "action": {"type": "string"},
            "file": {"type": "string"},
            "lines": {"type": "number"},
            "files": {"type": "number"},
            "ext": {"type": "string"},
            "mode": {"type": "string"},
            "findings": {"type": "array", "items": {"type": "object"}},
            "total_findings": {"type": "number"},
            "counts": {"type": "object"},
            "engines_na": {"type": "array", "items": {"type": "string"}},
            "clean": {"type": "boolean"},
            "reason": {"type": "string"},
            "detail": {"type": "string"},
            "presentation": {"type": "object"},
        },
    },
    "code_outline": {
        "type": "object",
        "required": ["status", "presentation"],
        "properties": {
            "status": {"type": "string"},
            "tool": {"type": "string"},
            "action": {"type": "string"},
            "file": {"type": "string"},
            "lines": {"type": "number"},
            "docstring": {"type": "string"},
            "imports": {"type": "array", "items": {"type": "string"}},
            "classes": {"type": "array", "items": {"type": "object"}},
            "functions": {"type": "array", "items": {"type": "object"}},
            "files": {"type": "array", "items": {"type": "object"}},
            "files_outlined": {"type": "number"},
            "truncated": {"type": "boolean"},
            "reason": {"type": "string"},
            "detail": {"type": "string"},
            "presentation": {"type": "object"},
        },
    },
    "code_explain": {
        "type": "object",
        "required": ["status", "presentation"],
        "properties": {
            "status": {"type": "string"},
            "file": {"type": "string"},
            "lines": {"type": "number"},
            "bytes": {"type": "number"},
            "docstring": {"type": "string"},
            "imports": {"type": "array", "items": {"type": "string"}},
            "classes": {"type": "array", "items": {"type": "object"}},
            "functions": {"type": "array", "items": {"type": "object"}},
            "symbol": {"type": "object"},
            "scope": {"type": "string"},
            "callers_truncated": {"type": "boolean"},
            "reason": {"type": "string"},
            "detail": {"type": "string"},
            "presentation": {"type": "object"},
        },
    },
    "code_scaffold": {
        "type": "object",
        "required": ["status", "presentation"],
        "properties": {
            "status": {"type": "string"},
            "reason": {"type": "string"},
            "detail": {"type": "string"},
            "tool": {"type": "string"},
            "action": {"type": "string"},
            "new_name": {"type": "string"},
            "source": {"type": "string"},
            "renames": {"type": "object"},
            "files": {"type": "array", "items": {"type": "object"}},
            "output": {"type": "object"},
            "skipped": {"type": "array", "items": {"type": "string"}},
            "total_lines": {"type": "number"},
            "tokens_renamed": {"type": "number"},
            "validated_ok": {"type": "number"},
            "validated_bad": {"type": "number"},
            "warnings": {"type": "array", "items": {"type": "string"}},
            "gate": {"type": "object"},
            "cegis": {"type": "object"},
            "presentation": {"type": "object"},
        },
    },
    "code_generate": {
        "type": "object",
        "required": ["status", "model", "shapes", "stats", "presentation"],
        "properties": {
            "status": {"type": "string"},
            "root": {"type": "string"},
            "target": {"type": "string"},
            "skipped_files": {"type": "number"},
            "shapes": {"type": "array", "items": {"type": "object"}},
            "stats": {"type": "object"},
            "model": {"type": "object"},
            "reason": {"type": "string"},
            "detail": {"type": "string"},
            "presentation": {"type": "object"},
        },
    },
    "code_run": {
        "type": "object",
        "required": ["status", "exit_code", "stdout", "stderr", "presentation"],
        "properties": {
            "status": {"type": "string"},
            "reason": {"type": "string"},
            "detail": {"type": "string"},
            "language": {"type": "string"},
            "exit_code": {"oneOf": [{"type": "number"}, {"type": "null"}]},
            "signal": {"type": "string"},
            "timed_out": {"type": "boolean"},
            "stdout": {"type": "string"},
            "stderr": {"type": "string"},
            "stdout_bytes": {"type": "number"},
            "stderr_bytes": {"type": "number"},
            "stdout_total_bytes": {"type": "number"},
            "stderr_total_bytes": {"type": "number"},
            "stdout_truncated": {"type": "boolean"},
            "stderr_truncated": {"type": "boolean"},
            "stdout_dropped": {"type": "number"},
            "stderr_dropped": {"type": "number"},
            "phase": {"type": "string"},
            "stages": {"type": "array", "items": {"type": "string"}},
            "duration_ms": {"type": "number"},
            "isolation": {"type": "object"},
            "limits": {"type": "object"},
            "network": {"type": "boolean"},
            "workspace": {"type": "string"},
            "presentation": {"type": "object"},
        },
    },
    "code_search": {
        "type": "object",
        "required": ["status", "presentation"],
        "properties": {
            "status": {"type": "string"},
            "root": {"type": "string"},
            "target": {"type": "string"},
            "query": {"type": "string"},
            "regex": {"type": "boolean"},
            "case_sensitive": {"type": "boolean"},
            "glob": {"type": "string"},
            "matches": {"type": "array", "items": {"type": "object"}},
            "total_matches": {"type": "number"},
            "files_scanned": {"type": "number"},
            "files_matched": {"type": "number"},
            "skipped_files": {"type": "number"},
            "truncated": {"type": "boolean"},
            "reason": {"type": "string"},
            "detail": {"type": "string"},
            "presentation": {"type": "object"},
        },
    },
    "code_symbols": {
        "type": "object",
        "required": ["status", "presentation"],
        "properties": {
            "status": {"type": "string"},
            "name": {"type": "string"},
            "root": {"type": "string"},
            "scope": {"type": "string"},
            "definitions": {"type": "array", "items": {"type": "object"}},
            "callers": {"type": "array", "items": {"type": "object"}},
            "files_scanned": {"type": "number"},
            "truncated": {"type": "boolean"},
            "reason": {"type": "string"},
            "detail": {"type": "string"},
            "presentation": {"type": "object"},
        },
    },
    "code_docs": {
        "type": "object",
        "required": ["status", "presentation"],
        "properties": {
            "status": {"type": "string"},
            "query": {"type": "string"},
            "target": {"type": "string"},
            "package": {"type": "string"},
            "hits": {"type": "array", "items": {"type": "object"}},
            "total_hits": {"type": "number"},
            "files_scanned": {"type": "number"},
            "truncated": {"type": "boolean"},
            "reason": {"type": "string"},
            "detail": {"type": "string"},
            "presentation": {"type": "object"},
        },
    },
    "code_git": {
        "type": "object",
        "required": ["status", "presentation"],
        "properties": {
            "status": {"type": "string"},
            "action": {"type": "string"},
            "root": {"type": "string"},
            "argv": {"type": "array", "items": {"type": "string"}},
            "exit_code": {"type": "number"},
            "stdout": {"type": "string"},
            "stderr": {"type": "string"},
            "truncated": {"type": "boolean"},
            "reason": {"type": "string"},
            "detail": {"type": "string"},
            "presentation": {"type": "object"},
        },
    },
}


#: MCP tool annotations. Hints only (a client must not trust them), but they
#: are how a client tells a read from an execution before it asks the person.
_READ_ONLY_ANNOTATIONS = {"readOnlyHint": True, "destructiveHint": False,
                          "idempotentHint": True, "openWorldHint": False}
_MUTATING_ANNOTATIONS = {"readOnlyHint": False, "destructiveHint": False,
                         "idempotentHint": False, "openWorldHint": True}


def tool_specs():
    """The tool list, with schemas a client renders as arguments.

    Every tool advertises a structured output schema, because every reply
    carries one: the argument the text renders, as data.
    """
    specs = [
        {
            "name": "code_status",
            "description": (
                "Report which base checkout the seam resolved and from where "
                "(REBAR_HOME, the vendor/rebar submodule, or a sibling), "
                "whether its HEAD matches model/BASE_PIN and the gitlink, "
                "which checkpoints and lint engines exist, and which base "
                "tool sources can be imported."),
            "inputSchema": {"type": "object", "properties": {}},
        },
        {
            "name": "code_review",
            "description": (
                "Review code with the base's deterministic engines: ruff and "
                "pyflakes when installed, node --check for JavaScript, and "
                "pure-AST structural checks (long functions, deep nesting, "
                "duplicate shapes, mutable defaults). Pass a file for a "
                "grounded finding list with line numbers, or a directory for "
                "a whole-tree lint. mode=security selects the bandit rules. "
                "No comment is generated; the engine's message is the whole "
                "message."),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "File or directory, relative to the "
                                       "repository or absolute."},
                    "mode": {
                        "type": "string", "enum": ["lint", "security"],
                        "default": "lint",
                        "description": "lint (default) or the security rules."},
                },
                "required": ["target"],
            },
        },
        {
            "name": "code_outline",
            "description": (
                "Map one Python module as the parser sees it: docstring, "
                "imports, classes with their methods, functions with argument "
                "counts and line spans. Every line of the outline comes from "
                "the AST, nothing is summarized in prose."),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "The Python file to map."},
                },
                "required": ["target"],
            },
        },
        {
            "name": "code_explain",
            "description": (
                "Explain a Python file, and optionally one symbol, expression, "
                "call, decorator, or imported name in it (e.g. 'add', "
                "'Class.method', 'Depends(get_db)', '@app.get(\"/items\")', "
                "'Path(\"foo\").read_text()'), from parsed AST facts and static "
                "import/docstring resolution with exact file:line citations. "
                "scope bounds the call-site scan (default: the file's "
                "directory; pass '.' for the repository)."),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "The Python file to explain."},
                    "symbol": {
                        "type": "string", "default": "",
                        "description": "Optional definition (name or Class.method) "
                                       "or expression/call/decorator/import to "
                                       "explain in detail."},
                    "scope": {
                        "type": "string", "default": "",
                        "description": "Directory the caller scan is bounded "
                                       "to; default the target's directory."},
                },
                "required": ["target"],
            },
        },
        {
            "name": "code_scaffold",
            "description": (
                "Stamp a template tree into a new app with one shared rename "
                "map, using the base's CEGIS loop: when the tree gate fails "
                "and names a renamed token, that segment is dropped and the "
                "scaffold re-verified, with every drop recorded. The "
                "instruction is the base grammar, for example "
                "'scaffold app from templates/react renaming Foo to Bar'. "
                "template_root is where those tree names resolve."),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "instruction": {
                        "type": "string",
                        "description": "The scaffold command, in the base's "
                                       "own grammar."},
                    "template_root": {
                        "type": "string", "default": "",
                        "description": "Directory the template tree names "
                                       "resolve under; default the "
                                       "repository."},
                },
                "required": ["instruction"],
            },
        },
        {
            "name": "code_generate",
            "description": (
                "Discover shapes in a Python tree, derive each one's slots "
                "from its own statements, synthesize its ticket, and - when "
                "use_model is true and torch, a checkpoint and the retrieval "
                "index are present - fill the slots through the branch's "
                "measured generation path and grade the result on the parse / "
                "structure / literal / exact ladder. Without a model the "
                "reply is the plan, with the missing component named."),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string", "default": "",
                        "description": "File or directory to discover in; "
                                       "default the repository."},
                    "limit": {"type": "number", "default": 3},
                    "use_model": {
                        "type": "boolean", "default": False,
                        "description": "Fill the slots with the byte model "
                                       "instead of only planning them."},
                    "ckpt": {"type": "string", "default": ""},
                    "gate_ckpt": {"type": "string", "default": ""},
                    "index": {"type": "string", "default": ""},
                    "dev": {"type": "string", "default": "cpu"},
                },
            },
        },
        {
            "name": "code_run",
            "description": (
                "Run a snippet, a test or a build in a disposable workspace "
                "under TMPDIR and return its exit code, stdout and stderr. "
                "Snippet languages: python, bash, sh, node, bun, ruby, perl, "
                "lua, php, typescript, go, rust, c, cpp, java and sql; "
                "compiled languages run their compile and run stages under "
                "one deadline. The run gets a clean environment, kernel "
                "limits (wall clock, address space, file size, processes, "
                "open files) and, when bubblewrap is installed, a mount "
                "namespace where only the workspace is writable, /tmp is "
                "private and the network is unshared unless network=true. "
                "Runtimes that reserve address space (node, typescript, go, "
                "rust, java) refuse a memory_mb below their measured floor; "
                "java/javac commands receive bounded JVM options. command is "
                "exec'd as a list; a command string requires shell=true. "
                "files are written into the workspace first (relative paths "
                "only). deps are python dependencies: a local tree inside "
                "the workspace goes on PYTHONPATH, a local wheel/sdist is "
                "installed offline, and a package name is installed only "
                "when the network is allowed. isolation reports what the "
                "host actually provided; the rlimit fallback cannot block "
                "the network."),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "language": {
                        "type": "string",
                        "enum": list(runner.LANGUAGES), "default": "python",
                        "description": "Interpreter for code, or command "
                                       "for an explicit argv."},
                    "code": {
                        "type": "string", "default": "",
                        "description": "The snippet to run."},
                    "command": {
                        "oneOf": [
                            {"type": "array", "items": {"type": "string"}},
                            {"type": "string"}],
                        "description": "argv to exec instead of a snippet; a "
                                       "string needs shell=true."},
                    "files": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                        "description": "Relative path -> text content, "
                                       "written into the workspace."},
                    "stdin": {
                        "type": "string",
                        "description": "Text for standard input; absent "
                                       "means closed."},
                    "timeout_s": {"type": "number",
                                  "default": runner.DEFAULT_TIMEOUT_S},
                    "memory_mb": {"type": "number",
                                  "default": runner.DEFAULT_MEMORY_MB,
                                  "description": "Address-space cap; node "
                                                 "and java need at least "
                                                 "2048, go at least 1024."},
                    "output_kb": {"type": "number",
                                  "default": runner.DEFAULT_OUTPUT_KB,
                                  "description": "Cap per stream."},
                    "disk_mb": {"type": "number",
                                "default": runner.DEFAULT_DISK_MB},
                    "network": {"type": "boolean", "default": False,
                                "description": "Allow the run to share the "
                                               "host network."},
                    "shell": {"type": "boolean", "default": False,
                              "description": "Allow a command string to be "
                                             "interpreted by bash."},
                    "env": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                        "description": "Extra environment names; loader and "
                                       "startup hooks are refused."},
                    "deps": {
                        "type": "array", "items": {"type": "string"},
                        "description": "Local workspace trees, local "
                                        "wheel/sdist files, or package "
                                        "names (needs network=true)."},
                    "keep_workspace": {"type": "boolean", "default": False},
                },
            },
        },
        {
            "name": "code_search",
            "description": (
                "Search a file or tree for literal text or a regular "
                "expression and return file:line:column matches, optionally "
                "with surrounding context. Binary and oversized files are "
                "skipped, a glob narrows the walk, and truncated says the "
                "match cap was reached. This is the discovery verb: find a "
                "name, an error string or a config key before reading files."),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string",
                              "description": "Text or regex to find."},
                    "target": {"type": "string", "default": "",
                               "description": "File or directory, relative "
                                              "to the repository or absolute; "
                                              "default the repository."},
                    "regex": {"type": "boolean", "default": False},
                    "case_sensitive": {"type": "boolean", "default": True},
                    "glob": {"type": "string", "default": "",
                             "description": "Only paths matching this glob, "
                                            "e.g. '*.py' or 'codegen/*.py'."},
                    "context": {"type": "number", "default": 0,
                                "description": "Lines of context around each "
                                               "match (0-3)."},
                    "max_results": {"type": "number", "default": 50},
                },
                "required": ["query"],
            },
        },
        {
            "name": "code_symbols",
            "description": (
                "Find where a name is defined and where it is called: every "
                "matching definition (nested and qualified names included) "
                "with file, line and signature, plus every call site with the "
                "function that encloses it. scope bounds the scan (default: "
                "the target). One parse per file; both lists are capped and "
                "truncated says so."),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": {"type": "string",
                             "description": "Bare name or Class.method."},
                    "target": {"type": "string", "default": ""},
                    "scope": {"type": "string", "default": "",
                              "description": "Directory to scan; default the "
                                             "target."},
                    "limit": {"type": "number", "default": 20},
                },
                "required": ["name"],
            },
        },
        {
            "name": "code_docs",
            "description": (
                "Search and cite documentation across local markdown/rst/txt "
                "files, Python docstrings, and/or any installed Python package "
                "in the active environment, returning ranked excerpts with "
                "exact file:line citations."),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string",
                              "description": "Topic, symbol, or keywords to find."},
                    "target": {"type": "string", "default": "",
                               "description": "Local file or directory to search "
                                              "(default: repository root unless "
                                              "only package is given)."},
                    "package": {"type": "string", "default": "",
                                "description": "Installed Python package or module "
                                               "name (e.g. 'pathlib', 'json', 'pytest')."},
                    "max_results": {"type": "number", "default": 15},
                },
                "required": ["query"],
            },
        },
        {
            "name": "code_git",
            "description": (
                "Read-only git queries in a repository: status, diff "
                "(optionally staged), log and show, with output bounded. "
                "The argv is built from a closed action set, so no call can "
                "write, add, commit or push, and it is echoed in the reply. "
                "root defaults to this repository; path is a pathspec inside "
                "it."),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string",
                               "enum": list(codeinspect.GIT_ACTIONS),
                               "default": "status"},
                    "root": {"type": "string", "default": "",
                             "description": "Repository to query; default "
                                            "this checkout."},
                    "path": {"type": "string", "default": "",
                             "description": "Pathspec inside the repository."},
                    "rev": {"type": "string", "default": "",
                            "description": "Revision for diff, log or show."},
                    "staged": {"type": "boolean", "default": False},
                    "limit": {"type": "number", "default": 10},
                    "stat": {"type": "boolean", "default": False},
                },
            },
        },
    ]
    for spec in specs:
        spec["outputSchema"] = OUTPUT_SCHEMAS[spec["name"]]
        # Annotations are hints a client may use to decide whether a call
        # needs approval. Everything here only reads the repository except
        # code_run, which executes code (in a disposable sandbox).
        spec["annotations"] = (
            _MUTATING_ANNOTATIONS if spec["name"] == "code_run"
            else _READ_ONLY_ANNOTATIONS)
    return specs


# --- handlers ---------------------------------------------------------------

def do_status(_args):
    """The seam's own report, plus what this process can see."""
    report = rebar_paths.report()
    report["status"] = "done"
    report["python"] = sys.version.split()[0]
    report["executable"] = sys.executable
    try:
        import torch
        report["torch"] = getattr(torch, "__version__", "present")
    except Exception:
        report["torch"] = ""
    report["lint"] = {name: bool(_tool(name))
                      for name in ("ruff", "pyflakes", "pytest")}
    report["runtimes"] = runner.runtime_info()
    report["server"] = SERVER_INFO
    return report


def _tool(name):
    """The executable a tool name resolves to, if it actually starts.

    ``codegen/serve`` starts the server with the checkout's interpreter. If
    that venv was not activated its ``bin/`` is not on PATH, and reporting an
    installed linter as missing would be a lie about this process's own
    environment. A shim that is on PATH but exits non-zero (an uninstalled
    pyenv/mise version) is reported as missing for the same reason.
    """
    found = shutil.which(name)
    if not found:
        beside = os.path.join(os.path.dirname(sys.executable), name)
        if os.path.isfile(beside) and os.access(beside, os.X_OK):
            found = beside
    if not found:
        return None
    try:
        done = proc.execute([found, "--version"], 20)
    except OSError:
        return None
    return found if done["exit_code"] == 0 else None


def do_review(args):
    return codeinspect.review(ROOT, args["target"], args.get("mode", "lint"))


def do_outline(args):
    return codeinspect.outline(ROOT, args["target"])


def do_explain(args):
    return codeinspect.explain(ROOT, args["target"], args.get("symbol", ""),
                               args.get("scope", ""))


def do_scaffold(args):
    return codeinspect.scaffold(ROOT, args["instruction"],
                                args.get("template_root", ""))


def do_generate(args):
    return codeinspect.generate(
        ROOT, args.get("target", ""), limit=int(args.get("limit", 3)),
        use_model=bool(args.get("use_model", False)),
        ckpt=args.get("ckpt", ""), gate_ckpt=args.get("gate_ckpt", ""),
        index=args.get("index", ""), dev=args.get("dev", "cpu"))


def do_run(args):
    return runner.run(
        code=args.get("code", ""),
        language=args.get("language", "python"),
        command=args.get("command"),
        files=args.get("files"),
        stdin=args.get("stdin"),
        timeout_s=args.get("timeout_s", runner.DEFAULT_TIMEOUT_S),
        memory_mb=args.get("memory_mb", runner.DEFAULT_MEMORY_MB),
        output_kb=args.get("output_kb", runner.DEFAULT_OUTPUT_KB),
        disk_mb=args.get("disk_mb", runner.DEFAULT_DISK_MB),
        network=bool(args.get("network", False)),
        shell=bool(args.get("shell", False)),
        env=args.get("env"),
        deps=args.get("deps"),
        keep_workspace=bool(args.get("keep_workspace", False)))


def do_search(args):
    return codeinspect.search(
        ROOT, args["query"], target=args.get("target", ""),
        regex=bool(args.get("regex", False)),
        case_sensitive=bool(args.get("case_sensitive", True)),
        glob=args.get("glob", ""), context=args.get("context", 0),
        max_results=args.get("max_results", 50))


def do_symbols(args):
    # `root` is the documented MCP spelling; `target` is the internal one the
    # CLI and older callers use. Both name the tree to scope the search to.
    target = args.get("target") or args.get("root") or ""
    return codeinspect.symbols(
        ROOT, args["name"], target=target,
        scope=args.get("scope", ""), limit=args.get("limit", 20))


def do_docs(args):
    return codeinspect.docs(
        ROOT, args["query"], target=args.get("target", ""),
        package=args.get("package", ""),
        max_results=args.get("max_results", 15))


def do_git(args):
    root = ROOT
    if args.get("root"):
        root = codeinspect.resolve_target(ROOT, args["root"])
        if root is None:
            return {"status": "na", "reason": "no_target",
                    "detail": "no file or directory at %r under %s"
                              % (args["root"], ROOT)}
        if not os.path.isdir(root):
            root = os.path.dirname(root)
    return codeinspect.git(
        root, action=args.get("action", "status"), path=args.get("path", ""),
        rev=args.get("rev", ""), staged=bool(args.get("staged", False)),
        limit=args.get("limit", 10), stat=bool(args.get("stat", False)))


# --- replies ----------------------------------------------------------------
#
# The text block is what a session shows and what a model reasons about, so it
# is a summary: the outcome, the file or shape it came from, and what was
# missing when it could not run. The fields stay in structuredContent.

def fence(lang, body):
    """A fenced block, with the empty case made explicit."""
    return "```%s\n%s\n```" % (lang, (body or "").rstrip() or "(empty)")


def _gate_bad(gate):
    """Whether the base's tree gate reports a failure."""
    if not isinstance(gate, dict):
        return False
    if gate.get("error"):
        return True
    return (gate.get("import_smoke") is False
            or gate.get("entry") is False
            or (gate.get("undefined_bad") or 0) > 0)


def _na_text(payload, what):
    return "Not %s: %s (%s)." % (what, payload.get("detail") or "no detail",
                                 payload.get("reason") or "unspecified")


def text_status(payload):
    pin = payload.get("pin") or {}
    checkpoints = [name for name, there in
                   (payload.get("checkpoints") or {}).items() if there]
    tools = payload.get("tools") or {}
    lines = [
        "- Base: `%s` (%s)" % (payload.get("base") or "missing",
                               payload.get("source") or "none"),
        "- Pin: `%s`, %s" % (payload.get("base_pin") or "(none)",
                             "matches HEAD" if pin.get("ok")
                             else (pin.get("reason") or "not checked")),
        "- Gitlink: `%s`" % (payload.get("gitlink") or "(none)"),
        "- Checkpoints: %s" % (", ".join(checkpoints) or "none"),
        "- Torch: %s" % (payload.get("torch") or "missing"),
        "- Lint engines: %s" % ", ".join(
            "%s=%s" % (name, "yes" if there else "no")
            for name, there in (payload.get("lint") or {}).items()),
        "- Base tools: %s" % ", ".join(
            "%s=%s" % (name, "yes" if path else "no")
            for name, path in tools.items()),
    ]
    if payload.get("skipped"):
        lines += ["", "Skipped checkouts:"] + [
            "- %s" % reason for reason in payload["skipped"]]
    return "\n".join(lines)


def text_review(payload):
    if payload.get("status") != "done":
        return _na_text(payload, "reviewed")
    findings = payload.get("findings") or []
    where = ("`%s`: %s files, %s lines" % (
        payload.get("file"), payload.get("files"), payload.get("lines"))
        if payload.get("files") is not None
        else "`%s`: %s lines" % (payload.get("file"), payload.get("lines")))
    head = ("%s, %s mode, %s finding%s%s."
            % (where, payload.get("mode"),
               payload.get("total_findings", len(findings)),
               "" if payload.get("total_findings") == 1 else "s",
               ", clean" if payload.get("clean") else ""))
    lines = [head]
    if findings:
        lines += ["", "| location | engine | code | message |",
                  "| --- | --- | --- | --- |"]
        for finding in findings[:12]:
            loc = finding.get("citation") or str(finding.get("line") or "")
            msg = (finding.get("message") or "").replace("|", "\\|")[:120]
            if finding.get("hint"):
                msg += " — " + finding["hint"].replace("|", "\\|")
            lines.append("| `%s` | %s | %s | %s |" % (
                loc, finding.get("engine") or "",
                finding.get("code") or "", msg))
        if len(findings) > 12:
            lines.append("| | | | ... %d more |" % (len(findings) - 12))
    engines_na = payload.get("engines_na") or []
    if engines_na:
        lines += ["", "Not available on this machine: %s."
                  % ", ".join("`%s`" % name for name in engines_na)]
    return "\n".join(lines)


def text_outline(payload):
    if payload.get("status") != "done":
        return _na_text(payload, "outlined")
    if payload.get("files"):
        lines = ["`%s`: %s files, %s lines."
                 % (payload.get("file"), payload.get("files_outlined"),
                    payload.get("lines"))]
        for row in payload["files"]:
            lines += ["", "### `%s` (%s lines)"
                      % (row.get("file"), row.get("lines"))]
            lines += _outline_rows(row)
        if payload.get("truncated"):
            lines += ["", "Truncated: the file cap left later files out."]
        return "\n".join(lines)
    lines = ["`%s`: %s lines." % (payload.get("file"), payload.get("lines"))]
    lines += _outline_rows(payload)
    return "\n".join(lines)


def _outline_rows(payload):
    """The per-file part of an outline: docstring, imports, classes, functions."""
    lines = []
    if payload.get("docstring"):
        lines += ["", "> %s" % payload["docstring"]]
    if payload.get("imports"):
        lines += ["", "Imports: %s" % ", ".join(
            "`%s`" % name for name in payload["imports"])]
    if payload.get("classes"):
        lines += ["", "| class | line | methods |", "| --- | --- | --- |"]
        for row in payload["classes"]:
            lines.append("| `%s` | %s | %s |" % (
                row.get("name"), row.get("line"),
                ", ".join("`%s`" % name for name in row.get("methods") or [])
                or "-"))
    if payload.get("functions"):
        lines += ["", "| function | line | span | args |",
                  "| --- | --- | --- | --- |"]
        for row in payload["functions"]:
            lines.append("| `%s` | %s | %s | %s |" % (
                row.get("name"), row.get("line"), row.get("span"),
                row.get("args")))
    if not (payload.get("classes") or payload.get("functions")):
        lines += ["", "No top-level classes or functions."]
    return lines


def text_explain(payload):
    if payload.get("status") != "done":
        return _na_text(payload, "explained")
    lines = ["`%s`: %s lines, %s bytes."
             % (payload.get("file"), payload.get("lines"),
                payload.get("bytes"))]
    if payload.get("docstring"):
        lines += ["", "> %s" % payload["docstring"].strip().splitlines()[0]]
    if payload.get("imports"):
        lines += ["", "Imports: %s" % ", ".join(
            "`%s`" % name for name in payload["imports"])]
    if payload.get("classes"):
        lines += ["", "Classes:"]
        for row in payload["classes"]:
            lines.append("- `%s` at line %s, %s lines, %d methods"
                         % (row.get("name"), row.get("line"),
                            row.get("span"), len(row.get("methods") or [])))
    if payload.get("functions"):
        lines += ["", "Functions:"]
        for row in payload["functions"]:
            lines.append("- `%s` at line %s, %s lines%s"
                         % (row.get("signature"), row.get("line"),
                            row.get("span"),
                            (", " + row["docstring"]) if row.get("docstring")
                            else ""))
    symbol = payload.get("symbol")
    if symbol:
        lines += ["", "`%s` (%s), line %s, %s lines: %s"
                  % (symbol.get("name"), symbol.get("kind"),
                     symbol.get("line"), symbol.get("span"),
                     symbol.get("signature"))]
        if symbol.get("decorators"):
            lines.append("Decorators: %s" % ", ".join(
                "`@%s`" % name for name in symbol["decorators"]))
        if symbol.get("docstring"):
            lines += ["", fence("text", symbol["docstring"])]
        if symbol.get("statements"):
            lines += ["", "| line | kind | statement |",
                      "| --- | --- | --- |"]
            for row in symbol["statements"][:15]:
                lines.append("| %s | %s | `%s` |" % (
                    row.get("line"), row.get("kind"),
                    (row.get("text") or "").replace("|", "\\|")))
        if symbol.get("occurrences"):
            lines += ["", "Occurrences:"]
            for row in symbol["occurrences"][:10]:
                lines.append("- `%s:%s` in `%s`" % (
                    row.get("file"), row.get("line"),
                    row.get("in") or "(module)"))
        if symbol.get("resolved"):
            lines += ["", "Resolved symbols:"]
            for row in symbol["resolved"][:10]:
                loc = ("%s:%s" % (row.get("file"), row.get("line"))
                       if row.get("line") else (row.get("file") or ""))
                doc = (" — " + row["docstring"].splitlines()[0][:100]
                       if row.get("docstring") else "")
                lines.append("- `%s` (%s) at `%s`: `%s`%s" % (
                    row.get("symbol"), row.get("kind"), loc,
                    row.get("signature") or "", doc))
        if symbol.get("callers"):
            lines += ["", "Called from:"]
            for row in symbol["callers"][:10]:
                mark = ("" if row.get("match") != "suffix"
                        else " via `%s` (name only)" % row.get("callee"))
                lines.append("- `%s:%s` in `%s`%s" % (
                    row.get("file"), row.get("line"),
                    row.get("in") or "(module)", mark))
        elif not symbol.get("resolved") and not symbol.get("occurrences"):
            lines += ["", "No call site found under `%s`. The scope defaults "
                      "to the file's directory; pass scope='.' to search the "
                      "repository (tests included)." % payload.get("scope")]
        if symbol.get("callers_truncated"):
            lines.append("(the call-site list is capped; more may exist)")
        if symbol.get("callees_defined_in_repo"):
            lines += ["", "Calls into definitions here: %s" % ", ".join(
                "`%s` (%s:%s)" % (row.get("name"), row.get("file"),
                                  row.get("line"))
                for row in symbol["callees_defined_in_repo"][:8])]
    return "\n".join(lines)


def text_scaffold(payload):
    if payload.get("status") != "done":
        return _na_text(payload, "scaffolded")
    out = payload.get("files") or []
    lines = ["Scaffolded `%s` from `%s`: %d files, %s lines, %d tokens "
             "renamed." % (payload.get("new_name"), payload.get("source"),
                           len(out), payload.get("total_lines"),
                           payload.get("tokens_renamed") or 0)]
    renames = payload.get("renames") or {}
    if renames:
        lines.append("Renames: %s" % ", ".join(
            "`%s` -> `%s`" % pair for pair in renames.items()))
    if out:
        lines += ["", "| out | from | lines | renamed | validated |",
                  "| --- | --- | --- | --- | --- |"]
        for row in out[:15]:
            lines.append("| `%s` | `%s` | %s | %s | %s |" % (
                row.get("out"), row.get("template") or row.get("src") or "-",
                row.get("lines"), row.get("renamed"), row.get("validated")))
    # The base returns the stamped text in ``output``; a table of names is not
    # the thing the caller asked for, so show a bounded slice of it here and
    # say what stayed in structuredContent.
    output = payload.get("output") or {}
    if output:
        lines += ["", "Generated files:"]
        budget, shown = 60, 0
        for name in list(output)[:3]:
            body = str(output[name]).splitlines()
            cut = body[:max(0, budget)]
            note = ("" if len(cut) == len(body)
                    else " (first %d of %d lines)" % (len(cut), len(body)))
            lines += ["", "`%s`%s:" % (name, note), fence("", "\n".join(cut))]
            budget -= len(cut)
            shown += 1
            if budget <= 0:
                break
        if shown < len(output):
            left = len(output) - shown
            lines.append("(%d more file%s in structuredContent.output)"
                         % (left, "" if left == 1 else "s"))
    if payload.get("skipped"):
        lines += ["", "Skipped: %s." % ", ".join(payload["skipped"][:10])]
    if payload.get("warnings"):
        lines += ["", "Warnings: %s." % "; ".join(payload["warnings"][:5])]
    gate = payload.get("gate")
    if isinstance(gate, dict):
        lines += ["", "Tree gate: %s" % ("failed" if _gate_bad(gate)
                                         else "passed")]
        for error in (gate.get("errors") or [])[:4]:
            lines.append("- %s" % error)
    cegis = payload.get("cegis")
    if isinstance(cegis, dict):
        lines += ["", "CEGIS dropped %d segment%s over %d pass%s, %s."
                  % (len(cegis.get("dropped") or []),
                     "" if len(cegis.get("dropped") or []) == 1 else "s",
                     cegis.get("passes") or 0,
                     "" if (cegis.get("passes") or 0) == 1 else "es",
                     "gate clean" if cegis.get("terminated_clean")
                     else "gate still failing")]
        for row in (cegis.get("dropped") or [])[:6]:
            lines.append("- dropped `%s` (gate named `%s`)"
                         % (row.get("segment"), row.get("gate_named")))
    return "\n".join(lines)


def text_generate(payload):
    if payload.get("status") != "done":
        return _na_text(payload, "generated")
    model = payload.get("model") or {}
    stats = payload.get("stats") or {}
    lines = ["`%s`: %s shapes discovered, %s eligible, %s filled."
             % (payload.get("target") or ".", stats.get("shapes"),
                stats.get("eligible"), stats.get("filled"))]
    if model.get("status") != "done":
        lines.append("Model fills: na (%s)." % (model.get("reason") or
                                               "unspecified"))
    for row in payload.get("shapes") or []:
        shape = row.get("shape") or {}
        lines += ["", "### `%s` (%s, %s statements)"
                  % (shape.get("qualname"), shape.get("kind"),
                     shape.get("statements")),
                  "", "Ticket: `%s`" % row.get("ticket"),
                  "", "Slots: %s" % (", ".join(
                      "`%s`" % slot.get("text") for slot in row.get("slots") or [])
                      or "none")]
        gates = row.get("gates")
        if isinstance(gates, dict):
            lines.append("Gates: %s" % ", ".join(
                "%s=%s" % (key, value) for key, value in gates.items()))
        for fill in (row.get("fills") or [])[:8]:
            lines.append("- `%s` -> `%s`%s" % (
                fill.get("slot"), fill.get("gen"),
                " (unchanged)" if fill.get("same") else ""))
    return "\n".join(lines)


def text_run(payload):
    if payload.get("status") == "refused":
        return _na_text(payload, "run")
    lines = ["Run `%s`: %s." % (payload.get("language") or "command",
                               runner.summary(payload))]
    if payload.get("timed_out"):
        lines.append("The deadline ended it; the process group was killed.")
    for key, label in (("stdout", "stdout"), ("stderr", "stderr")):
        text = payload.get(key) or ""
        if not text:
            continue
        cut = text[:4000]
        lines += ["", "%s:" % label, fence("", cut)]
        if len(text) > len(cut):
            lines.append("(%d more characters in structuredContent)"
                         % (len(text) - len(cut)))
        if payload.get(key + "_truncated"):
            lines.append("(%s truncated: %d bytes dropped)"
                         % (label, payload.get(key + "_dropped") or 0))
    isolation = payload.get("isolation") or {}
    if isolation:
        lines += ["", "Isolation: %s; network %s; pids %s." % (
            isolation.get("engine"), isolation.get("network"),
            isolation.get("pids"))]
    return "\n".join(lines)


def text_search(payload):
    if payload.get("status") != "done":
        return _na_text(payload, "searched")
    total = payload.get("total_matches") or 0
    matched = payload.get("files_matched") or 0
    scanned = payload.get("files_scanned") or 0
    lines = ["`%s`: %d match%s in %d file%s, %d file%s scanned%s."
             % (payload.get("target") or ".",
                total, "" if total == 1 else "es",
                matched, "" if matched == 1 else "s",
                scanned, "" if scanned == 1 else "s",
                ", truncated" if payload.get("truncated") else "")]
    if not total:
        lines.append("No match for `%s`." % payload.get("query"))
        if payload.get("skipped_files"):
            lines.append("%d file%s skipped (binary, oversized or unreadable)."
                         % (payload["skipped_files"],
                            "" if payload["skipped_files"] == 1 else "s"))
        return "\n".join(lines)
    last = None
    for row in (payload.get("matches") or [])[:40]:
        if row.get("file") != last:
            lines += ["", "`%s`" % row.get("file")]
            last = row.get("file")
        number = row.get("line")
        before = row.get("before") or []
        for offset, text in enumerate(before):
            lines.append("  %s | %s" % (number - len(before) + offset,
                                        text[:200]))
        lines.append("- %s:%s `%s`" % (number, row.get("column"),
                                       (row.get("text") or "").strip()[:200]))
        for offset, text in enumerate(row.get("after") or [], 1):
            lines.append("  %s | %s" % (number + offset, text[:200]))
    if total > 40:
        lines.append("(%d more in structuredContent.matches)" % (total - 40))
    return "\n".join(lines)


def text_symbols(payload):
    if payload.get("status") != "done":
        return _na_text(payload, "searched")
    defs = payload.get("definitions") or []
    calls = payload.get("callers") or []
    lines = ["`%s` under `%s`: %d definition%s, %d call site%s%s."
             % (payload.get("name"), payload.get("scope") or ".",
                len(defs), "" if len(defs) == 1 else "s",
                len(calls), "" if len(calls) == 1 else "s",
                ", truncated" if payload.get("truncated") else "")]
    if defs:
        lines += ["", "Definitions:"]
        for row in defs[:10]:
            lines.append("- `%s` (%s) at `%s:%s` %s"
                         % (row.get("qualname"), row.get("kind"),
                            row.get("file"), row.get("line"),
                            row.get("signature") or ""))
    else:
        lines.append("No definition named `%s`." % payload.get("name"))
    if calls:
        lines += ["", "Called from:"]
        for row in calls[:15]:
            lines.append("- `%s:%s` in `%s`"
                         % (row.get("file"), row.get("line"),
                            row.get("in") or "(module)"))
    return "\n".join(lines)


def text_docs(payload):
    if payload.get("status") != "done":
        return _na_text(payload, "searched")
    hits = payload.get("hits") or []
    scope_parts = []
    if payload.get("package"):
        scope_parts.append("package `%s`" % payload["package"])
    if payload.get("target") or not payload.get("package"):
        scope_parts.append("`%s`" % (payload.get("target") or "."))
    lines = ["Docs for `%s` in %s: %d hit%s (%d file%s scanned%s)." % (
        payload.get("query"), " + ".join(scope_parts),
        payload.get("total_hits", len(hits)),
        "" if payload.get("total_hits", len(hits)) == 1 else "s",
        payload.get("files_scanned") or 0,
        "" if payload.get("files_scanned") == 1 else "s",
        ", truncated" if payload.get("truncated") else "")]
    if not hits:
        lines.append("No matching documentation found.")
        return "\n".join(lines)
    lines.append("")
    for row in hits[:20]:
        lines.append("- `%s` (`%s`, %s): %s" % (
            row.get("citation") or ("%s:%s" % (row.get("file"), row.get("line"))),
            row.get("symbol") or "", row.get("kind") or "doc",
            (row.get("excerpt") or "")[:200]))
    return "\n".join(lines)


def text_git(payload):
    if payload.get("status") != "done":
        return _na_text(payload, "queried")
    lines = ["`git %s` in `%s`: exit %s%s."
             % (payload.get("action"), payload.get("root"),
                payload.get("exit_code"),
                ", truncated" if payload.get("truncated") else "")]
    body = payload.get("stdout") or ""
    if body:
        lines += ["", fence(
            "diff" if payload.get("action") in ("diff", "show") else "",
            body[:6000])]
        if len(body) > 6000:
            lines.append("(%d more characters in structuredContent)"
                         % (len(body) - 6000))
    if payload.get("stderr"):
        lines += ["", fence("", payload["stderr"][:2000])]
    if not body and not payload.get("stderr"):
        lines.append("(no output)")
    return "\n".join(lines)


RENDERERS = {"code_status": text_status, "code_review": text_review,
             "code_outline": text_outline, "code_explain": text_explain,
             "code_scaffold": text_scaffold, "code_generate": text_generate,
             "code_run": text_run, "code_search": text_search,
             "code_symbols": text_symbols, "code_docs": text_docs,
             "code_git": text_git}

HANDLERS = {"code_status": do_status, "code_review": do_review,
            "code_outline": do_outline, "code_explain": do_explain,
            "code_scaffold": do_scaffold, "code_generate": do_generate,
            "code_run": do_run, "code_search": do_search,
            "code_symbols": do_symbols, "code_docs": do_docs,
            "code_git": do_git}

_VERDICTS = {"done": "done", "abstain": "na", "na": "na"}


def presentation(payload):
    """The part of a reply a call row draws, in the size a row needs.

    A row states the verdict, the file or shape, the count that matters and
    the reason when there is none. All of it is derivable from the payload, and
    none of it is the reply itself: a client that stores this slice does not
    store the reply twice.
    """
    status = payload.get("status") or "done"
    pin = payload.get("pin") or {}
    model = payload.get("model") if isinstance(payload.get("model"), dict) else {}
    shapes = payload.get("shapes")
    return {
        "verdict": _VERDICTS.get(status, status),
        "tool": payload.get("tool") or payload.get("action") or "",
        "file": payload.get("file") or payload.get("target") or "",
        "reason": payload.get("reason") or pin.get("reason") or "",
        "findings": (payload.get("total_findings")
                     if payload.get("total_findings") is not None
                     else len(payload.get("findings") or [])),
        "shapes": len(shapes) if isinstance(shapes, list) else 0,
        "model": model.get("status") or "",
        "ready": bool(payload.get("ready")),
    }


# --- JSON-RPC ---------------------------------------------------------------

def send(payload):
    sys.stdout.write(json.dumps(payload, default=str) + "\n")
    sys.stdout.flush()


def _error_response(request_id, code, message):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": code, "message": message}}


def _fail_dispatch(request_id, code, message):
    if request_id is None:
        log("dropped notification: %s" % message)
        return None
    return _error_response(request_id, code, message)


def dispatch(request):
    """One JSON-RPC message in, the response object out.

    Returns None for a notification, which takes no answer. The stdio loop
    and the HTTP transport both go through here, so the two surfaces cannot
    disagree about what a tool call means.
    """
    if not isinstance(request, dict):
        return _error_response(
            None, -32600,
            "a JSON-RPC message must be an object, got %s"
            % type(request).__name__)
    method = request.get("method")
    request_id = request.get("id")
    if not isinstance(method, str):
        return _fail_dispatch(request_id, -32600,
                              "method must be a string, got %r" % (method,))
    params = request.get("params")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        return _fail_dispatch(request_id, -32602,
                              "params must be an object, got %s"
                              % type(params).__name__)
    if method == "initialize":
        requested = params.get("protocolVersion")
        version = (requested if requested in SUPPORTED_PROTOCOLS
                   else PROTOCOL_VERSION)
        return {"jsonrpc": "2.0", "id": request_id,
                "result": {"protocolVersion": version,
                           "capabilities": {"tools": {"listChanged": False}},
                           "serverInfo": SERVER_INFO}}
    elif method in ("notifications/initialized", "initialized",
                    "notifications/cancelled"):
        return None  # notifications carry no id and take no answer
    elif method == "ping":
        return {"jsonrpc": "2.0", "id": request_id, "result": {}}
    elif method == "tools/list":
        return {"jsonrpc": "2.0", "id": request_id,
                "result": {"tools": tool_specs()}}
    elif method == "tools/call":
        name = params.get("name")
        if not isinstance(name, str):
            return _fail_dispatch(
                request_id, -32602,
                "tools/call needs a tool name string, got %r" % (name,))
        handler = HANDLERS.get(name)
        if handler is None:
            return _fail_dispatch(request_id, -32602,
                                  "unknown tool %r" % name)
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return _fail_dispatch(
                request_id, -32602,
                "arguments must be an object, got %s"
                % type(arguments).__name__)
        try:
            payload = handler(arguments)
        except KeyError as exc:
            return _fail_dispatch(request_id, -32602,
                                  "missing argument %s" % exc)
        except Exception as exc:  # a tool error is content, not a dead session
            log("%s failed: %s" % (name, traceback.format_exc().strip()))
            return {"jsonrpc": "2.0", "id": request_id,
                    "result": {"content": [
                        {"type": "text",
                         "text": "%s failed: %s: %s" % (
                             name, type(exc).__name__, exc)}],
                        "isError": True}}
        # Every reply carries the slice a call row needs, computed once here so
        # the tools cannot disagree about what a verdict looks like.
        payload["presentation"] = presentation(payload)
        render = RENDERERS.get(name)
        text = (render(payload) if render is not None
                else json.dumps(payload, indent=2, default=str))
        return {"jsonrpc": "2.0", "id": request_id,
                "result": {"content": [{"type": "text", "text": text}],
                           "structuredContent": payload}}
    if request_id is not None:
        return _error_response(request_id, -32601,
                               "unsupported method %r" % method)
    return None


def handle(request):
    """One JSON-RPC message in, at most one response out.

    A malformed message or a dispatcher bug gets an error reply; it must not
    end a session that is otherwise healthy.
    """
    try:
        payload = dispatch(request)
    except Exception:
        log("request failed: %s" % traceback.format_exc().strip())
        payload = _error_response(
            request.get("id") if isinstance(request, dict) else None,
            -32603, "internal error")
    if payload is not None:
        send(payload)


def main():
    log("ready, %d tools, base %s" % (
        len(tool_specs()), rebar_paths.resolved()["source"] or "missing"))
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except ValueError as exc:
            log("undecodable line: %s" % exc)
            continue
        if isinstance(request, list):  # batch
            for one in request:
                handle(one)
            continue
        handle(request)
    return 0


if __name__ == "__main__":
    sys.exit(main())
