"""Structured explanation of arbitrary Python source, without running it.

The explanation is deterministic static analysis: ``ast`` for structure and
``symtable`` for real lexical scopes, over any Python text or file. It answers
the questions a reader asks about a definition - what it is for, what goes in,
what comes out, how control flows, what it touches, how complex it is, which
patterns it uses - and a line-level note per statement. Nothing is imported,
executed or evaluated, and a name is never interpreted: a decorator is
reported as the decorator written, a base as the base written.

Honesty rules, enforced by the suite:

* Purpose comes from the docstring or is ``unavailable``. A name is never
  turned into a claimed purpose.
* Every note is derived from a node type, so an unknown construct is labelled
  with its node name (``trystar``), not explained by a guess.
* Cross-module resolution is not attempted: bases, decorators and called
  names are shown as written, and calls that leave this unit are marked
  ``external`` with effects unknown.
* The optional model phrasing (``model_phrase``) is a hook, never a source
  of facts. With no core import or no checkpoint it returns ``unavailable``
  with the reason, and the deterministic report stays complete on its own.

Public surface::

    analyze_source(source, filename)      full structured explanation
    analyze_path(path, root=None)         the same, reading a .py file safely
    explain_definition(source, name)      one definition, by qualname or name
    explain_snippet(source, name=None)     source text, not a path
    outline_source(source, filename)      the module map (signatures, params,
                                          returns, docs, nested defs,
                                          decorators, bases, async)
    outline_path(path, root=None)
    review_source(source, filename)       structural findings with line numbers
    model_phrase(report)                  optional phrasing hook, honest
    render_text(report)                   the human view
"""
import argparse
import ast
import builtins
import importlib.util
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
try:                                        # imported as codegen.explain
    from . import definitions as _defs
    from . import proc
except ImportError:                         # run as codegen/explain.py
    import definitions as _defs
    import proc

MAX_FILE_BYTES = 400_000
MAX_NOTES = 400
SEVERITY_RANK = {"error": 0, "warning": 1, "info": 2}

LIMITATIONS = [
    "static analysis only: the source is parsed, never imported or executed",
    "names are not resolved across modules: bases and decorators are shown "
    "as written, and annotations are not evaluated",
    "recursion is proven only through calls resolvable inside this unit; "
    "method dispatch through an arbitrary object is not resolved",
    "a missing docstring means purpose is unavailable, not inferred",
    "effects are structural: attribute assignment, discarded calls, with "
    "blocks and raises are reported, but a function's actual I/O is unknown",
]


# ------------------------------------------------------------------- safety

def read_python(path, root=None, max_bytes=MAX_FILE_BYTES):
    """Read a Python file under a size cap, optionally confined to a root.

    Returns ``(source, None)`` or ``(None, error_dict)``. Only regular
    ``.py`` files are read; with ``root`` the resolved path must stay inside
    it. Nothing is followed out of the file: no imports, no includes.
    """
    raw = os.path.expanduser(str(path))
    real = os.path.realpath(raw)
    if root is not None:
        root_real = os.path.realpath(os.path.expanduser(str(root)))
        try:
            inside = os.path.commonpath([root_real, real]) == root_real
        except ValueError:              # different drives
            inside = False
        if not inside:
            return None, {"error": "outside-root",
                          "message": "%s is outside %s" % (real, root_real)}
    if not os.path.isfile(real):
        return None, {"error": "not-a-file", "message": "%s is not a file" % raw}
    if os.path.splitext(real)[1].lower() != ".py":
        return None, {"error": "not-python",
                      "message": "only .py files are read, got %s" % raw}
    size = os.path.getsize(real)
    if size > max_bytes:
        return None, {"error": "too-large",
                      "message": "%d bytes exceeds the %d byte cap"
                                 % (size, max_bytes)}
    try:
        with open(real, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read(), None
    except OSError as exc:
        return None, {"error": "unreadable", "message": str(exc)}


# --------------------------------------------------------------- the report

def _imports(tree):
    out = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                out.append({"kind": "import", "module": a.name,
                            "name": a.name, "as": a.asname,
                            "line": node.lineno})
        elif isinstance(node, ast.ImportFrom):
            mod = "." * node.level + (node.module or "")
            for a in node.names:
                out.append({"kind": "from", "module": mod, "name": a.name,
                            "as": a.asname, "line": node.lineno})
    return out


def _module_doc(tree):
    try:
        doc = ast.get_docstring(tree, clean=True)
    except TypeError:
        return None
    if not doc:
        return None
    first = doc.strip().splitlines()[0].strip()
    return _first(first, 100) if first else None


def _first(text, limit):
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _has_main_guard(tree):
    for node in tree.body:
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if (isinstance(test, ast.Compare)
                and any(isinstance(c, ast.Constant)
                        and c.value == "__main__" for c in test.comparators)
                and any(isinstance(n, ast.Name) and n.id == "__name__"
                        for n in ast.walk(test))):
            return True
    return False


def _module_patterns(tree, defs):
    counts = {}
    for d in defs:
        for p in d.patterns:
            counts[p["name"]] = counts.get(p["name"], 0) + 1
    own = []
    if _has_main_guard(tree):
        own.append({"name": "script-entry-point",
                    "evidence": "if __name__ == '__main__' guard"})
    if any(isinstance(n, (ast.ImportFrom, ast.Import))
           and any(a.name == "*" for a in getattr(n, "names", []))
           for n in ast.walk(tree)):
        own.append({"name": "star-import",
                    "evidence": "from x import *"})
    assigns = [n for n in tree.body if isinstance(n, (ast.Assign,
                                                     ast.AnnAssign))]
    if assigns:
        own.append({"name": "module-state",
                    "evidence": "%d module-level assignment(s)" % len(assigns)})
    if any(isinstance(n, ast.Try) for n in tree.body):
        own.append({"name": "module-level-try",
                    "evidence": "a try block at module level"})
    if _module_doc(tree):
        own.append({"name": "documented-module",
                    "evidence": "module docstring present"})
    return {"counts": counts, "own": own}


def _inputs(d):
    items = []
    if d.kind == "class":
        items = ["base: " + b for b in d.bases]
        if not items:
            items = ["no base class"]
        return items
    for p in d.params:
        text = p.name
        if p.annotation:
            text += ": " + p.annotation
        if p.default is not None:
            text += " = " + p.default
        items.append("%s (%s)" % (text, p.kind))
    for c in d.captures:
        items.append("%s (captured from %s)" % (c["name"], c["from"]))
    for g in d.free_globals:
        items.append("%s (module-level reference)" % g)
    if d.nonlocals:
        items.append("nonlocal: " + ", ".join(d.nonlocals))
    if not items:
        items.append("no parameters; nothing captured")
    return items


def _outputs(d):
    if d.kind == "class":
        out = ["instances of %s" % d.name]
        if d.fields:
            out.append("class fields: " + ", ".join(
                f["name"] + (": " + f["annotation"] if f["annotation"] else "")
                for f in d.fields))
        if d.methods:
            out.append("%d method(s)" % len(d.methods))
        return out
    out = []
    if d.returns:
        out.append("annotated return: " + d.returns)
    for r in d.returns_observed[:4]:
        out.append("returns " + r)
    if d.returns_none:
        out.append("returns None (explicit)")
    for y in d.yields[:4]:
        out.append("yields " + y)
    if d.raises:
        out.append("raises " + ", ".join(d.raises))
    if not out:
        out.append("no return or yield: returns None implicitly")
    return out


def _control_flow(d):
    pats = {p["name"] for p in d.patterns}
    return {"decisions": max(0, d.complexity.get("cyclomatic", 1) - 1),
            "branches": d.complexity.get("branches", 0),
            "loops": d.complexity.get("loops", 0),
            "returns": d.complexity.get("returns", 0),
            "awaits": d.awaits,
            "max_nesting": d.nesting,
            "has_try": "exception-handling" in pats,
            "has_with": "context-manager" in pats,
            "has_match": "match-statement" in pats,
            "has_comprehension": "comprehension" in pats}


def _enrich(d):
    out = d.to_dict(full=True)
    out["signature"] = d.signature
    out["purpose"] = d.docstring
    out["purpose_status"] = "documented" if d.docstring else "unavailable"
    out["inputs"] = _inputs(d)
    out["outputs"] = _outputs(d)
    out["control_flow"] = _control_flow(d)
    return out


def _summary(defs):
    kinds = {}
    for d in defs:
        kinds[d.kind] = kinds.get(d.kind, 0) + 1
    return {
        "definitions": len(defs),
        "classes": kinds.get("class", 0),
        "functions": kinds.get("function", 0),
        "methods": kinds.get("method", 0),
        "nested_functions": kinds.get("nested function", 0),
        "async": sum(1 for d in defs if d.is_async),
        "generators": sum(1 for d in defs if d.is_generator),
        "decorated": sum(1 for d in defs if d.decorators),
        "closures": sum(1 for d in defs if d.captures),
        "recursive": sum(1 for d in defs if d.recursion["direct"]
                         or d.recursion["mutual"]),
        "max_cyclomatic": max([d.complexity.get("cyclomatic", 1)
                               for d in defs] or [1]),
    }


def analyze_source(source, filename="<snippet>"):
    """The full structured explanation of one Python source text."""
    tree, err = _defs.parse(source, filename)
    if err is not None:
        return {"status": "error", "tool": "explain", "action": "explain",
                "file": filename, "lines": len(source.splitlines()), **err}
    defs = _defs.extract(tree, source, filename)
    module_doc = _module_doc(tree)
    notes = _defs.notes_for(tree)[:MAX_NOTES]
    module_cc = _defs.complexity_for(tree)
    return {
        "status": "done",
        "tool": "explain",
        "action": "explain",
        "file": filename,
        "language": "python",
        "lines": len(source.splitlines()),
        "module": {
            "docstring": module_doc,
            "purpose_status": "documented" if module_doc else "unavailable",
            "imports": _imports(tree),
            "patterns": _module_patterns(tree, defs),
        },
        "summary": _summary(defs),
        "complexity": {
            "cyclomatic": module_cc["cyclomatic"],
            "max_definition": max([d.complexity.get("cyclomatic", 1)
                                   for d in defs] or [1]),
            "max_nesting": max([d.nesting for d in defs] or [0]),
        },
        "side_effects": _defs.side_effects_for(tree),
        "definitions": [_enrich(d) for d in defs],
        "line_notes": notes,
        "limitations": list(LIMITATIONS),
    }


def analyze_path(path, root=None, max_bytes=MAX_FILE_BYTES):
    """Read one .py path safely and explain it; errors are returned, not raised."""
    source, err = read_python(path, root=root, max_bytes=max_bytes)
    if err is not None:
        return {"status": "error", "tool": "explain", "action": "explain",
                "file": str(path), **err}
    return analyze_source(source, os.path.realpath(os.path.expanduser(str(path))))


def explain_snippet(source, name=None):
    """Explain source text (not a path); optionally one definition in it."""
    if name:
        return explain_definition(source, name, filename="<snippet>")
    return analyze_source(source, "<snippet>")


def explain_definition(source, name, filename="<snippet>"):
    """One definition of the source, by exact qualname, suffix or plain name."""
    report = analyze_source(source, filename)
    if report["status"] != "done":
        return report
    defs = report["definitions"]
    exact = [d for d in defs if d["qualname"] == name]
    cands = exact or [d for d in defs if d["name"] == name
                      or d["qualname"].endswith("." + name)]
    if len(cands) == 1:
        return {"status": "done", "tool": "explain",
                "action": "explain-definition", "file": filename,
                "definition": cands[0],
                "module_docstring": report["module"]["docstring"],
                "limitations": report["limitations"]}
    if not cands:
        return {"status": "not-found", "tool": "explain",
                "action": "explain-definition", "file": filename,
                "query": name,
                "candidates": [d["qualname"] for d in defs[:20]]}
    return {"status": "ambiguous", "tool": "explain",
            "action": "explain-definition", "file": filename,
            "query": name, "candidates": [d["qualname"] for d in cands]}


def explain_path(path, name=None, root=None, max_bytes=MAX_FILE_BYTES):
    """Explain a file, or one definition in it, by path."""
    source, err = read_python(path, root=root, max_bytes=max_bytes)
    if err is not None:
        return {"status": "error", "tool": "explain", "action": "explain",
                "file": str(path), **err}
    real = os.path.realpath(os.path.expanduser(str(path)))
    if name:
        return explain_definition(source, name, filename=real)
    return analyze_source(source, real)


# ------------------------------------------------------------------ outline

def outline_source(source, filename="<snippet>"):
    """The module map: every definition with its signature and structure.

    Keeps the base handler's keys (``docstring``, ``imports``, ``classes``,
    ``functions``) so it can replace ``rebar_code.outline`` directly, and
    adds the richer ``definitions`` list plus ``counts``.
    """
    report = analyze_source(source, filename)
    if report["status"] != "done":
        return {**report, "tool": "outline", "action": "outline"}
    defs = report["definitions"]
    classes = [{"name": d["name"], "qualname": d["qualname"],
                "line": d["lineno"], "span": d["end_lineno"] - d["lineno"] + 1,
                "bases": d["bases"], "keywords": d["keywords"],
                "decorators": [x["text"] for x in d["decorators"]],
                "docstring": d["docstring"], "fields": d["fields"],
                "methods": d["methods"],
                "nested_classes": d["nested_classes"]}
               for d in defs if d["kind"] == "class"]
    functions = [{"name": d["name"], "qualname": d["qualname"],
                  "line": d["lineno"],
                  "span": d["end_lineno"] - d["lineno"] + 1,
                  "kind": d["kind"], "signature": d["signature"],
                  "async": d["is_async"], "generator": d["is_generator"],
                  "params": len(d["params"]),
                  "returns": d["returns"], "docstring": d["docstring"],
                  "decorators": [x["text"] for x in d["decorators"]],
                  "captures": d["captures"],
                  "recursion": d["recursion"]}
                 for d in defs if d["kind"] != "class"]
    return {"status": "done", "tool": "outline", "action": "outline",
            "file": filename, "lines": report["lines"],
            "docstring": report["module"]["docstring"],
            "doc_status": report["module"]["purpose_status"],
            "imports": sorted({
                i["module"] if i["kind"] == "import"
                else i["module"] + ("" if i["module"].endswith(".") else ".")
                + i["name"]
                for i in report["module"]["imports"]})[:30],
            "classes": classes, "functions": functions,
            "definitions": [d["qualname"] for d in defs],
            "counts": report["summary"],
            "limitations": report["limitations"]}


def outline_path(path, root=None, max_bytes=MAX_FILE_BYTES):
    source, err = read_python(path, root=root, max_bytes=max_bytes)
    if err is not None:
        return {"status": "error", "tool": "outline", "action": "outline",
                "file": str(path), **err}
    return outline_source(
        source, os.path.realpath(os.path.expanduser(str(path))))


# ------------------------------------------------------------------- review

def _call_roots(nodes):
    roots = set()
    for n in nodes:
        if isinstance(n, ast.Call):
            f = n.func
            while isinstance(f, ast.Attribute):
                f = f.value
            if isinstance(f, ast.Name):
                roots.add(f.id)
    return roots


def _structural_findings(tree, defs, source):
    findings = []

    def add(severity, code, line, message, definition=None):
        findings.append({"severity": severity, "code": code, "line": line,
                         "message": message, "definition": definition})

    if not _module_doc(tree):
        add("info", "module-docstring", 1, "module has no docstring")
    seen = {}
    for d in defs:
        where = d.qualname
        span = d.end_lineno - d.lineno + 1
        cc = d.complexity.get("cyclomatic", 1)
        if span > 60:
            add("warning", "long-function", d.lineno,
                "%s spans %d lines" % (where, span), where)
        if d.nesting > 4:
            add("warning", "deep-nesting", d.lineno,
                "%s nests %d blocks deep" % (where, d.nesting), where)
        if cc > 10:
            add("warning", "high-complexity", d.lineno,
                "%s has cyclomatic complexity %d" % (where, cc), where)
        n_plain = sum(1 for p in d.params
                      if p.name not in ("self", "cls"))
        if n_plain > 5:
            add("info", "too-many-params", d.lineno,
                "%s takes %d parameters (self/cls excluded)"
                % (where, n_plain), where)
        if d.returns_observed and d.returns_none:
            add("warning", "inconsistent-return", d.lineno,
                "%s returns a value and bare None" % where, where)
        if d.globals_declared:
            add("warning", "global-write", d.lineno,
                "%s declares global %s" % (where, ", ".join(
                    d.globals_declared)), where)
        if d.docstring is None and not d.name.startswith("_"):
            add("info", "missing-docstring", d.lineno,
                "%s has no docstring" % where, where)
        if d.name in dir(builtins):
            add("info", "shadows-builtin", d.lineno,
                "%s shadows the builtin %s" % (where, d.name), where)
        key = (d.parent, d.name)
        if key in seen:
            add("warning", "duplicate-definition", d.lineno,
                "%s redefines %s from line %d" % (where, d.name,
                                                 seen[key]), where)
        else:
            seen[key] = d.lineno
        for p in d.params:
            if p.default is not None and (
                    p.default.startswith("[") or p.default.startswith("{")
                    or p.default in ("list()", "dict()", "set()")):
                add("error", "mutable-default", d.lineno,
                    "%s: parameter %s has a mutable default %s"
                    % (where, p.name, p.default), where)
        loaded = {n.id for n in ast.walk(d.node)
                  if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        for p in d.params:
            if p.name in ("self", "cls") or p.name in loaded:
                continue
            add("info", "unused-parameter", d.lineno,
                "%s: parameter %s is never read" % (where, p.name), where)
        for call in d.calls_external:
            root = call["name"].split(".")[0].split("(")[0]
            if root in ("eval", "exec", "compile"):
                add("error", "dynamic-code", call["lines"][0],
                    "%s calls %s" % (where, root), where)
        for s, _, _ in _defs.own_scope(d.node):
            if isinstance(s, ast.ExceptHandler) and s.type is None:
                add("warning", "bare-except", s.lineno,
                    "%s has a bare except" % where, where)
            elif (isinstance(s, ast.ExceptHandler)
                  and _defs.describe_expr(s.type) in ("Exception",
                                                     "BaseException")):
                add("info", "broad-except", s.lineno,
                    "%s catches %s" % (where,
                                       _defs.describe_expr(s.type)), where)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and any(
                a.name == "*" for a in node.names):
            add("info", "star-import", node.lineno,
                "from %s import *" % (node.module or "."))
    findings.sort(key=lambda f: (SEVERITY_RANK[f["severity"]], f["line"],
                                 f["code"]))
    return findings


def _ruff_findings(source, filename):
    exe = shutil.which("ruff")
    if not exe:
        return [], "na: ruff not on PATH"
    cmd = [exe, "check", "--output-format=json", "--select=E,F,W",
           "--no-cache", "--stdin-filename", filename, "-"]
    try:
        r = proc.execute(cmd, 30, stdin=source.encode("utf-8"))
    except OSError as exc:
        return [], "na: %s: %s" % (type(exc).__name__, exc)
    if r["timed_out"]:
        return [], "na: TimeoutExpired: ruff killed after 30s"
    if r["exit_code"] not in (0, 1):
        return [], "na: ruff exit %s: %s" % (
            r["exit_code"], (r["stderr"] or "").strip()[:120])
    try:
        data = json.loads(r["stdout"] or "[]")
    except ValueError as exc:
        return [], "na: unreadable ruff output: %s" % exc
    if isinstance(data, dict):
        data = data.get("diagnostics", [])
    out = []
    for item in data:
        code = item.get("code") or "?"
        loc = item.get("location") or {}
        out.append({"severity": "warning" if code.startswith("W") else "error",
                    "code": "ruff:" + str(code),
                    "line": loc.get("row", 0),
                    "message": _first(item.get("message", ""), 160),
                    "definition": None})
    return out, "ok: %d finding(s)" % len(out)


def _pyflakes_findings(source, filename):
    if importlib.util.find_spec("pyflakes") is None:
        return [], "na: pyflakes not installed"
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "sample.py")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(source)
        try:
            r = proc.execute([sys.executable, "-m", "pyflakes", path], 30)
        except OSError as exc:
            return [], "na: %s: %s" % (type(exc).__name__, exc)
        if r["timed_out"]:
            return [], "na: TimeoutExpired: pyflakes killed after 30s"
    out = []
    for line in (r["stdout"] or "").splitlines():
        parts = line.split(":", 3)
        if len(parts) < 4:
            continue
        try:
            row = int(parts[1])
        except ValueError:
            continue
        msg = parts[3].strip()
        code = "pyflakes:undefined-name" if "undefined name" in msg else \
            "pyflakes"
        out.append({"severity": "error" if "undefined name" in msg else "warning",
                    "code": code, "line": row,
                    "message": _first(msg, 160), "definition": None})
    return out, "ok: %d finding(s)" % len(out)


def review_source(source, filename="<snippet>", use_engines=True):
    """Structural review of one source text: findings with line numbers.

    The structural checks are deterministic and always run. ``ruff`` and
    ``pyflakes`` run only when they are installed; ``engines`` says what each
    one did, including why it did not run, so a missing linter is visible
    instead of silently clean.
    """
    tree, err = _defs.parse(source, filename)
    if err is not None:
        return {"status": "error", "tool": "review", "action": "review",
                "file": filename, **err}
    defs = _defs.extract(tree, source, filename)
    findings = _structural_findings(tree, defs, source)
    engines = {"structural": "ok: %d finding(s)" % len(findings)}
    if use_engines:
        extra, engines["ruff"] = _ruff_findings(source, filename)
        findings.extend(extra)
        extra, engines["pyflakes"] = _pyflakes_findings(source, filename)
        findings.extend(extra)
    else:
        engines["ruff"] = engines["pyflakes"] = "not-run"
    findings.sort(key=lambda f: (SEVERITY_RANK[f["severity"]], f["line"],
                                 f["code"]))
    counts = {sev: sum(1 for f in findings if f["severity"] == sev)
              for sev in ("error", "warning", "info")}
    return {"status": "done", "tool": "review", "action": "review",
            "file": filename, "lines": len(source.splitlines()),
            "definitions": len(defs), "findings": findings[:60],
            "total_findings": len(findings), "counts": counts,
            "engines": engines,
            "limitations": [
                "no comment is generated: every message is the check's own",
                "a linter that is not installed is reported 'na', never "
                "treated as clean",
            ]}


def review_path(path, root=None, use_engines=True,
                max_bytes=MAX_FILE_BYTES):
    source, err = read_python(path, root=root, max_bytes=max_bytes)
    if err is not None:
        return {"status": "error", "tool": "review", "action": "review",
                "file": str(path), **err}
    return review_source(
        source, os.path.realpath(os.path.expanduser(str(path))),
        use_engines=use_engines)


# ------------------------------------------------------- optional model hook

def _phrase_prompt(report):
    """A short prompt carrying only deterministic facts, inside the reach."""
    first = (report.get("definitions") or [{}])[0]
    pats = list((report.get("module") or {}).get("patterns", {}).get(
        "counts", {}))[:4]
    return "# explain %s\n%s\n%s\n" % (
        os.path.basename(str(report.get("file", "snippet"))),
        " ".join(pats),
        first.get("signature", ""))


def model_phrase(report, ckpt=None, max_new_bytes=160, passes=2):
    """Optional: phrase the report with the REBAR byte model.

    The deterministic report is the fact. The model may only rephrase it, and
    its text is returned beside the report, never merged into it. When the
    core cannot be imported (no base checkout, no torch) or no checkpoint
    exists, this returns ``{"status": "unavailable", "reason": ...}`` and
    fabricates nothing. The reasoning path is the model's own extra passes
    (``n_passes``), used only when that attribute exists.
    """
    saved_path = list(sys.path)
    try:
        sys.path.insert(0, os.path.join(ROOT, "model"))
        import core  # noqa: E402  the repo's single seam onto the core
    except Exception as exc:            # ImportError, or a broken checkout
        return {"status": "unavailable",
                "reason": "%s: %s" % (type(exc).__name__, exc)}
    finally:
        sys.path[:] = saved_path
    ckpt = ckpt or core.V7_CKPT
    if not os.path.exists(ckpt):
        return {"status": "unavailable",
                "reason": "no checkpoint at %s" % ckpt}
    try:
        import torch
        model, _ck = core.load_model(ckpt)
        if os.path.exists(core.GATE_CKPT):
            core.load_gate(model)
        if hasattr(model, "n_passes"):
            model.n_passes = max(1, int(passes))
        prompt = _phrase_prompt(report)
        ids = torch.tensor(list(prompt.encode("utf-8")), dtype=torch.long)
        out, hits = core.decode(model, ids, max_new_bytes, topk=8,
                                temperature=0.5, stop=256)
        text = bytes(b for b in out if 0 <= b < 256).decode(
            "utf-8", "replace").strip()
        return {"status": "done", "text": text, "copy_hits": hits,
                "checkpoint": ckpt, "passes": getattr(model, "n_passes", 1),
                "note": "phrasing only; the deterministic report is the fact"}
    except Exception as exc:
        return {"status": "unavailable",
                "reason": "%s: %s" % (type(exc).__name__, exc)}


# --------------------------------------------------------------- rendering

def render_text(report):
    """The human view of an explain / outline / review report."""
    status = report.get("status")
    if status != "done":
        return "%s %s: %s" % (report.get("tool", "explain"),
                             report.get("error", status),
                             report.get("message", report.get("query", "")))
    action = report.get("action", "explain")
    if action in ("outline",):
        return _render_outline(report)
    if action in ("review",):
        return _render_review(report)
    if action == "explain-definition":
        return "\n".join(_render_definition(report["definition"], 0))
    return _render_explain(report)


def _render_explain(rep):
    out = ["%s: %d line(s), Python" % (rep["file"], rep["lines"])]
    mod = rep["module"]
    out.append("module purpose: %s" % (mod["docstring"] or
                                       "unavailable (no docstring)"))
    s = rep["summary"]
    out.append("summary: %d definition(s): %d class, %d function, %d method, "
               "%d nested; %d async, %d generator, %d closure, %d recursive; "
               "max cyclomatic %d" % (s["definitions"], s["classes"],
                                     s["functions"], s["methods"],
                                     s["nested_functions"], s["async"],
                                     s["generators"], s["closures"],
                                     s["recursive"], s["max_cyclomatic"]))
    if mod["patterns"]["counts"]:
        out.append("patterns: " + ", ".join(
            "%s x%d" % (k, v) for k, v in sorted(
                mod["patterns"]["counts"].items())))
    shown = 0
    for d in rep["definitions"]:
        if shown >= 40:
            out.append("... %d more definition(s), see --json"
                       % (len(rep["definitions"]) - shown))
            break
        out.extend(_render_definition(d, 2))
        shown += 1
    out.append("module statements:")
    for n in rep["line_notes"][:40]:
        out.append("  %4d %-12s %s" % (n["line"], n["category"], n["text"]))
    if len(rep["line_notes"]) > 40:
        out.append("  ... %d more note(s)" % (len(rep["line_notes"]) - 40))
    return "\n".join(out)


def _render_definition(d, indent):
    pad = " " * indent
    head = "%s [%s] line %d-%d  cc=%d" % (
        d["qualname"], d["kind"], d["lineno"], d["end_lineno"],
        d["complexity"].get("cyclomatic", 1))
    out = [pad + head, pad + "  " + d["signature"]]
    out.append(pad + "  purpose: %s" % (
        d["docstring"] or "unavailable (no docstring)"))
    if d["decorators"]:
        out.append(pad + "  decorators: " + ", ".join(
            x["text"] for x in d["decorators"]))
    out.append(pad + "  patterns: " + (", ".join(
        p["name"] for p in d["patterns"]) or "none"))
    out.append(pad + "  inputs: " + "; ".join(d["inputs"][:6]))
    out.append(pad + "  outputs: " + "; ".join(d["outputs"][:6]))
    if d["recursion"]["direct"] or d["recursion"]["mutual"]:
        out.append(pad + "  recursion: %s" % (
            "direct" if d["recursion"]["direct"]
            else "mutual with " + ", ".join(d["recursion"]["mutual"])))
    if d["side_effects"]:
        out.append(pad + "  effects: " + "; ".join(
            "%s (line %d, %s)" % (e["text"], e["line"], e["certainty"])
            for e in d["side_effects"][:6]))
    notes = d["line_notes"]
    for n in notes[:16]:
        out.append(pad + "    %4d %-10s %s" % (n["line"], n["category"],
                                              n["text"]))
    if len(notes) > 16:
        out.append(pad + "    ... %d more note(s)" % (len(notes) - 16))
    return out


def _render_outline(rep):
    out = ["%s: %d line(s)" % (rep["file"], rep["lines"]),
           "docstring: %s" % (rep["docstring"] or "unavailable (no docstring)")]
    if rep["imports"]:
        out.append("imports: " + ", ".join(rep["imports"][:20]))
    for c in rep["classes"]:
        out.append("class %s%s  line %d  %d method(s)" % (
            c["qualname"],
            ("(%s)" % ", ".join(c["bases"])) if c["bases"] else "",
            c["line"], len(c["methods"])))
        if c["fields"]:
            out.append("  fields: " + ", ".join(f["name"] for f in c["fields"]))
    for f in rep["functions"]:
        out.append("%-4d %-28s %s  [%s]%s" % (
            f["line"], f["qualname"], f["signature"], f["kind"],
            "  (captures %d)" % len(f["captures"]) if f["captures"] else ""))
    return "\n".join(out)


def _render_review(rep):
    out = ["%s: %d definition(s), %d finding(s) (%d error, %d warning, "
           "%d info)" % (rep["file"], rep["definitions"],
                         rep["total_findings"], rep["counts"]["error"],
                         rep["counts"]["warning"], rep["counts"]["info"]),
           "engines: " + ", ".join("%s=%s" % (k, v)
                                  for k, v in rep["engines"].items())]
    for f in rep["findings"]:
        out.append("%-7s line %-4d %-20s %s" % (
            f["severity"], f["line"], f["code"], f["message"]))
    return "\n".join(out)


# --------------------------------------------------------------------- CLI

def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Explain, outline or review Python source statically.")
    ap.add_argument("path", nargs="?", help="a .py file")
    ap.add_argument("--snippet", default=None,
                    help="source text instead of a path; '-' reads stdin")
    ap.add_argument("--definition", default=None,
                    help="explain one definition by name or qualname")
    ap.add_argument("--outline", action="store_true", help="module map")
    ap.add_argument("--review", action="store_true",
                    help="structural findings")
    ap.add_argument("--model", action="store_true",
                    help="also ask the byte model to phrase the report")
    ap.add_argument("--root", default=None,
                    help="confine file reads to this directory")
    ap.add_argument("--json", action="store_true", help="JSON output")
    args = ap.parse_args(argv)

    if args.snippet is not None:
        source = (sys.stdin.read() if args.snippet == "-"
                  else args.snippet)
        if args.outline:
            rep = outline_source(source, "<stdin>" if args.snippet == "-"
                                 else "<snippet>")
        elif args.review:
            rep = review_source(source, "<snippet>")
        else:
            rep = explain_snippet(source, args.definition)
    elif args.path:
        if args.outline:
            rep = outline_path(args.path, root=args.root)
        elif args.review:
            rep = review_path(args.path, root=args.root)
        else:
            rep = explain_path(args.path, name=args.definition,
                               root=args.root)
    else:
        ap.error("give a path or --snippet")
        return 2
    if args.model and rep.get("status") == "done":
        rep = dict(rep)
        rep["model_phrasing"] = model_phrase(rep)
    print(json.dumps(rep, indent=1) if args.json else render_text(rep))
    return 0 if rep.get("status") == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
