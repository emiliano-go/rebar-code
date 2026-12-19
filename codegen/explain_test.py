"""Regression suite for definitions/explain: complex definitions, generality,
honest gaps.

No checkpoint, GPU or linter is needed: everything here is structural, so the
suite runs anywhere and can be trusted in CI. What it pins:

* every complex definition in the fixture corpus is found and its structure
  (signature, params, return, docs, decorators, bases, async, nested) is right;
* the analysis is general, not keyed on fixture names: renaming every
  identifier must not change one structural fact (``rename invariance``);
* nothing is invented: a missing docstring is ``unavailable``, an unknown node
  is labelled with its node name, long literals are not echoed, and the model
  hook either phrased something or says why it could not;
* file reads are confined and capped, and suspicious source is only parsed.

Each check prints one line; the last line is the verdict.
"""
import ast
import json
import os
import re
import sys
import tempfile
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import definitions as D  # noqa: E402
import explain  # noqa: E402

FIXTURES = os.path.join(HERE, "fixtures")
TMP = os.environ.get("TMPDIR") or "/var/tmp"
PASS, FAIL = [], []

DEFINITION_KEYS = {
    "qualname", "name", "kind", "lineno", "end_lineno", "signature",
    "decorators", "bases", "keywords", "params", "returns", "docstring",
    "purpose", "purpose_status", "is_async", "is_generator", "is_method",
    "is_nested", "parent", "captures", "free_globals", "nonlocals",
    "globals_declared", "complexity", "statements", "nesting",
    "returns_observed", "returns_none", "yields", "awaits", "raises",
    "calls_internal", "calls_external", "recursion", "fields",
    "instance_attributes", "methods", "nested_classes", "side_effects",
    "patterns", "line_notes", "inputs", "outputs", "control_flow",
}


def check(name, got, want):
    ok = got == want
    (PASS if ok else FAIL).append(name)
    print("%-58s %s" % (name, "ok" if ok else
                       "FAIL  got=%r want=%r" % (got, want)))


def check_true(name, cond, detail=""):
    ok = bool(cond)
    (PASS if ok else FAIL).append(name)
    print("%-58s %s" % (name, "ok" if ok else "FAIL  %r" % (detail,)))


def fixture(name):
    with open(os.path.join(FIXTURES, name), encoding="utf-8") as fh:
        return fh.read()


def report(name):
    return explain.analyze_source(fixture(name), name)


def defs_by_name(rep):
    return {d["qualname"]: d for d in rep["definitions"]}


def patterns(d):
    return {p["name"] for p in d["patterns"]}


def check_corpus_is_complete():
    expected = {
        "class_hierarchy.py": [
            "Base", "Base.__init__", "Base.render", "Base.make", "Base.clean",
            "Base.label", "Mixin", "Mixin.render", "Leaf", "Leaf.__init__",
            "Leaf.render", "Leaf.Inner", "Leaf.Inner.deep"],
        "async_service.py": [
            "Client", "Client.__init__", "Client.__aenter__",
            "Client.__aexit__", "Client.fetch", "stream"],
        "closures.py": [
            "counter", "counter.bump", "make_handlers",
            "make_handlers.handler", "accumulate", "accumulate.add"],
        "dataclasses_typing.py": ["Box", "Box.map", "Point", "Point.norm"],
        "decorator_factory.py": [
            "retry", "retry.decorate", "retry.decorate.wrapper", "slow"],
        "generators.py": ["countdown", "chained", "squares", "agen"],
        "nested_class.py": [
            "build", "build.Worker", "build.Worker.run",
            "build.Worker.run.label", "build.Worker.Config"],
        "recursion.py": ["fib", "is_even", "is_odd", "flatten"],
    }
    total = 0
    for name, want in expected.items():
        rep = report(name)
        check("%s: parses" % name, rep["status"], "done")
        check("%s: every definition found" % name,
              sorted(defs_by_name(rep)), sorted(want))
        total += len(want)
    check("corpus: definitions correctly outlined", total, 46)


def check_class_hierarchy():
    rep = report("class_hierarchy.py")
    d = defs_by_name(rep)
    check("class: base recorded as written", d["Base"]["bases"], ["ABC"])
    check("class: multiple inheritance", d["Leaf"]["bases"], ["Base", "Mixin"])
    check_true("class: multiple-inheritance pattern",
               "multiple-inheritance" in patterns(d["Leaf"]))
    check("class: methods listed", d["Leaf"]["methods"],
          ["Leaf.__init__", "Leaf.render"])
    check("class: nested class listed", d["Leaf"]["nested_classes"],
          ["Leaf.Inner"])
    check("class: nested class kind", d["Leaf.Inner"]["kind"], "class")
    check("class: nested class parent", d["Leaf.Inner"]["parent"], "Leaf")
    check("class: annotated field", d["Base"]["fields"],
          [{"name": "registry", "annotation": "dict", "default": "{}",
            "line": 8}])
    check("class: decorators as written", [
        x["text"] for x in d["Base.render"]["decorators"]], ["abstractmethod"])
    check("class: classmethod decorator", [
        x["text"] for x in d["Base.make"]["decorators"]], ["classmethod"])
    check("class: staticmethod decorator", [
        x["text"] for x in d["Base.clean"]["decorators"]], ["staticmethod"])
    check("class: property decorator", [
        x["text"] for x in d["Base.label"]["decorators"]], ["property"])
    check("class: return annotation", d["Base.label"]["returns"], "str")
    check("class: init signature", d["Leaf.__init__"]["signature"],
          "def __init__(self, name: str, tag: str = 'leaf')")
    check("class: super call resolved to the base method",
          d["Leaf.__init__"]["calls_internal"],
          [{"name": "super().__init__", "to": "Base.__init__",
            "certainty": "possible"}])
    check_true("class: super is not self-recursion",
               not d["Leaf.__init__"]["recursion"]["direct"])
    check("class: undocumented method purpose", d["Leaf.render"]["purpose"],
          None)
    check("class: undocumented method is labelled",
          d["Leaf.render"]["purpose_status"], "unavailable")
    check("class: documented method purpose", d["Base.render"]["purpose"],
          "Subclasses must render themselves.")


def check_async():
    rep = report("async_service.py")
    d = defs_by_name(rep)
    stream = d["stream"]
    check_true("async: async def flag", stream["is_async"])
    check_true("async: async generator flag", stream["is_generator"])
    check_true("async: async-generator pattern",
               "async-generator" in patterns(stream))
    check("async: keyword-only param", stream["params"][-1],
          {"kind": "keyword-only", "name": "limit", "annotation": "int",
           "default": "3"})
    check("async: await count", stream["awaits"], 1)
    check("async: control flow awaits",
          stream["control_flow"]["awaits"], 1)
    check_true("async: async for counted as a loop",
               stream["control_flow"]["loops"] >= 1)
    check_true("async: await note present",
               any(n["category"] == "await" for n in stream["line_notes"]))
    fetch = d["Client.fetch"]
    check_true("async: context manager in method",
               "context-manager" in patterns(fetch))
    check_true("async: dunder methods are async methods",
               d["Client.__aenter__"]["is_async"]
               and d["Client.__aenter__"]["kind"] == "method")
    check("async: annotated return", fetch["returns"], "bytes")


def check_decorators():
    rep = report("decorator_factory.py")
    d = defs_by_name(rep)
    check("decorator: factory takes arguments",
          d["retry"]["signature"], "def retry(times: int = 2)")
    check_true("decorator: the factory is not itself decorated",
               "decorated" not in patterns(d["retry"]))
    check_true("decorator: wrapper is a closure",
               "closure" in patterns(d["retry.decorate.wrapper"]))
    check("decorator: wrapper captures both scopes", sorted(
        (c["name"], c["from"]) for c in d["retry.decorate.wrapper"]["captures"]),
        [("fn", "decorate"), ("times", "retry")])
    check("decorator: stacked decorators", [
        (x["text"], x["kind"]) for x in d["slow"]["decorators"]],
        [("retry(times=3)", "call"),
         ("functools.lru_cache(maxsize=None)", "call")])
    check_true("decorator: stack is a decorator-factory use",
               "decorator-factory" in patterns(d["slow"]))
    check_true("decorator: try/except seen",
               "exception-handling" in patterns(d["retry.decorate.wrapper"]))
    check("decorator: raises the kept exception",
          d["retry.decorate.wrapper"]["raises"], ["last"])


def check_generators():
    rep = report("generators.py")
    d = defs_by_name(rep)
    check_true("generator: yield makes a generator",
               d["countdown"]["is_generator"])
    check("generator: yielded expression", d["countdown"]["yields"], ["n"])
    check("generator: yield from kept",
          d["chained"]["yields"], ["from countdown(row)"])
    check_true("generator: a generator expression is not a generator "
               "function", not d["squares"]["is_generator"])
    check_true("generator: expression is a comprehension",
               "comprehension" in patterns(d["squares"]))
    check_true("generator: async generator", d["agen"]["is_async"]
               and d["agen"]["is_generator"])
    check("generator: annotated iterator", d["countdown"]["returns"],
          "Iterator[int]")


def check_closures():
    rep = report("closures.py")
    d = defs_by_name(rep)
    check("closure: captures the cell", d["counter.bump"]["captures"],
          [{"name": "value", "from": "counter"}])
    check("closure: nonlocal declared", d["counter.bump"]["nonlocals"],
          ["value"])
    check_true("closure: nonlocal is global-state",
               "global-state" in patterns(d["counter.bump"]))
    check("closure: loop variable captured",
          d["make_handlers.handler"]["captures"],
          [{"name": "i", "from": "make_handlers"}])
    check("closure: accumulator captures the total",
          d["accumulate.add"]["captures"],
          [{"name": "total", "from": "accumulate"}])
    check_true("closure: nested definition flagged",
               d["accumulate.add"]["is_nested"])


def check_dataclasses_typing():
    rep = report("dataclasses_typing.py")
    d = defs_by_name(rep)
    check("typing: generic base as written", d["Box"]["bases"],
          ["Generic[T]"])
    check("typing: dataclass decorator", d["Box"]["decorators"],
          [{"text": "dataclass", "kind": "named"}])
    check("typing: dataclass with arguments", d["Point"]["decorators"],
          [{"text": "dataclass(frozen=True)", "kind": "call"}])
    check("typing: fields with annotations and defaults", [
        (f["name"], f["annotation"], f["default"]) for f in d["Box"]["fields"]],
        [("value", "Optional[T]", "None"),
         ("items", "list[str]", "field(default_factory=list)")])
    check("typing: annotated method return as written", d["Box.map"]["returns"],
          "'Box'")
    check("typing: method parameter without annotation",
          d["Box.map"]["params"][-1],
          {"kind": "positional", "name": "fn", "annotation": None,
           "default": None})
    check("typing: float field default", [
        (f["name"], f["annotation"], f["default"]) for f in d["Point"]["fields"]],
        [("x", "float", None), ("y", "float", "0.0")])


def check_recursion():
    rep = report("recursion.py")
    d = defs_by_name(rep)
    check("recursion: direct", d["fib"]["recursion"],
          {"direct": True, "mutual": []})
    check("recursion: mutual", d["is_even"]["recursion"],
          {"direct": False, "mutual": ["is_odd"]})
    check("recursion: mutual the other way", d["is_odd"]["recursion"],
          {"direct": False, "mutual": ["is_even"]})
    check_true("recursion: inside a comprehension",
               d["flatten"]["recursion"]["direct"])
    check_true("recursion: cached function is decorated",
               "decorated" in patterns(d["fib"]))
    check("recursion: lru_cache as written", d["fib"]["decorators"],
          [{"text": "lru_cache(maxsize=None)", "kind": "call"}])


def check_nested_classes():
    rep = report("nested_class.py")
    d = defs_by_name(rep)
    check("nested: class in function", d["build.Worker"]["kind"], "class")
    check("nested: class parent", d["build.Worker"]["parent"], "build")
    check("nested: method of nested class", d["build.Worker.run"]["kind"],
          "method")
    check("nested: function in method",
          d["build.Worker.run.label"]["kind"], "nested function")
    check("nested: two-level capture",
          d["build.Worker.run.label"]["captures"],
          [{"name": "prefix", "from": "build"}])
    check("nested: class in class", d["build.Worker.Config"]["kind"], "class")
    check("nested: nested class field", d["build.Worker.Config"]["fields"],
          [{"name": "retries", "annotation": "int", "default": "2",
            "line": 17}])


def check_general_honesty():
    broken = explain.analyze_source("def broken(:\n    pass\n", "broken.py")
    check("honesty: syntax error is an error", broken["status"], "error")
    check("honesty: syntax error kind", broken["error"], "syntax")
    check("honesty: syntax error line", broken["line"], 1)
    check_true("honesty: syntax error names the line",
               "line 1" in broken["message"], broken["message"])

    empty = explain.analyze_source("", "empty.py")
    check("honesty: empty file parses", empty["status"], "done")
    check("honesty: empty file has no definitions",
          empty["summary"]["definitions"], 0)
    check("honesty: empty file has no purpose",
          empty["module"]["docstring"], None)
    check("honesty: complexity floor is one", empty["complexity"],
          {"cyclomatic": 1, "max_definition": 1, "max_nesting": 0})

    check("honesty: unknown statement is labelled by node name",
          D.describe_stmt(ast.Load()), ("load", "load"))
    check("honesty: unknown expression is labelled by node name",
          D.describe_expr(ast.Load()), "<load>")

    rep = report("class_hierarchy.py")
    d = defs_by_name(rep)
    check("honesty: no docstring means no purpose", d["Leaf.render"]["purpose"],
          None)
    check("honesty: no docstring is stated",
          d["Leaf.render"]["purpose_status"], "unavailable")
    check("honesty: docstring becomes purpose", d["Leaf"]["purpose"],
          "Multiple inheritance, a nested class, a default argument.")
    for name in ("class_hierarchy.py", "async_service.py", "closures.py",
                 "dataclasses_typing.py", "decorator_factory.py",
                 "generators.py", "nested_class.py", "recursion.py"):
        for item in report(name)["definitions"]:
            check_true("%s: purpose is documented or unavailable (%s)"
                       % (name, item["qualname"]),
                       (item["purpose"] is None)
                       == (item["purpose_status"] == "unavailable"))

    once = json.dumps(report("class_hierarchy.py"), sort_keys=True)
    twice = json.dumps(report("class_hierarchy.py"), sort_keys=True)
    check("honesty: analysis is deterministic", once == twice, True)


def check_model_hook():
    res = explain.model_phrase({"file": "x.py",
                                "module": {"patterns": {"counts": {}}},
                                "definitions": [{"signature": "def f()"}]})
    check_true("model: status is explicit",
               res.get("status") in ("done", "unavailable"), res)
    if res.get("status") == "unavailable":
        check_true("model: unavailable names the reason",
                   bool(res.get("reason")) and "text" not in res, res)
    else:
        check_true("model: text is not empty", bool(res.get("text")), res)
        check_true("model: text is phrasing only",
                   "phrasing" in res.get("note", ""), res)
    check_true("model: empty report never raises",
               explain.model_phrase({}).get("status") in ("done",
                                                          "unavailable"))


def check_review():
    src = textwrap.dedent('''
        def f(items=[], *, flag):
            try:
                return items[0]
            except:
                return None

        def g(x):
            return x
    ''')
    rev = explain.review_source(src, "m.py", use_engines=False)
    codes = [f["code"] for f in rev["findings"]]
    check_true("review: mutable default", "mutable-default" in codes, codes)
    check_true("review: bare except", "bare-except" in codes, codes)
    check_true("review: unused parameter", "unused-parameter" in codes, codes)
    check_true("review: inconsistent return",
               "inconsistent-return" in codes, codes)
    check("review: counts add up", sum(rev["counts"].values()),
          rev["total_findings"])
    check("review: engines not run on request",
          (rev["engines"]["ruff"], rev["engines"]["pyflakes"]),
          ("not-run", "not-run"))
    check("review: every finding is located",
          all(f["line"] > 0 and f["severity"] in ("error", "warning", "info")
              for f in rev["findings"]), True)
    live = explain.review_source(src, "m.py")
    check("review: structural engine always runs",
          live["engines"]["structural"].startswith("ok"), True)
    check_true("review: ruff has an explicit outcome",
               live["engines"]["ruff"].startswith(("ok", "na")),
               live["engines"])
    check_true("review: pyflakes has an explicit outcome",
               live["engines"]["pyflakes"].startswith(("ok", "na")),
               live["engines"])
    clean = explain.review_source(fixture("class_hierarchy.py"),
                                  "class_hierarchy.py", use_engines=False)
    check("review: a clean fixture has no errors", clean["counts"]["error"], 0)
    bad = explain.review_source("def broken(:\n", "broken.py")
    check("review: syntax error is an error", bad["status"], "error")


def check_paths():
    tmp = tempfile.mkdtemp(prefix="explain-test-", dir=TMP)
    root = os.path.join(tmp, "root")
    os.makedirs(root)
    good = os.path.join(root, "ok.py")
    with open(good, "w", encoding="utf-8") as fh:
        fh.write("x = 1\n")
    inside = os.path.join(root, "in.py")
    with open(inside, "w", encoding="utf-8") as fh:
        fh.write("def f():\n    return 1\n")
    outside = os.path.join(tmp, "out.py")
    with open(outside, "w", encoding="utf-8") as fh:
        fh.write("y = 2\n")
    txt = os.path.join(tmp, "notes.txt")
    with open(txt, "w", encoding="utf-8") as fh:
        fh.write("hello\n")
    big = os.path.join(tmp, "big.py")
    with open(big, "w", encoding="utf-8") as fh:
        fh.write("x = 1\n" * 100)
    link = os.path.join(root, "link.py")
    os.symlink(outside, link)

    check("path: reads a .py file", explain.read_python(good)[1], None)
    check("path: rejects non-python",
          explain.read_python(txt)[1]["error"], "not-python")
    check("path: rejects a directory",
          explain.read_python(tmp)[1]["error"], "not-a-file")
    check("path: rejects a missing file",
          explain.read_python(os.path.join(tmp, "nope.py"))[1]["error"],
          "not-a-file")
    check("path: enforces the size cap",
          explain.read_python(big, max_bytes=50)[1]["error"], "too-large")
    check("path: confines to a root",
          explain.read_python(outside, root=root)[1]["error"], "outside-root")
    check("path: follows no symlink out of the root",
          explain.read_python(link, root=root)[1]["error"], "outside-root")
    check("path: a file inside the root is read",
          explain.read_python(inside, root=root)[1], None)
    rep = explain.explain_path(txt)
    check("path: explain_path reports the refusal", rep["status"], "error")
    check("path: refusal is explicit", rep["error"], "not-python")
    rep = explain.explain_path(inside, root=root)
    check("path: explain_path reads inside the root", rep["status"], "done")
    check("path: report names the real file", rep["file"],
          os.path.realpath(inside))
    one = explain.explain_path(inside, name="f", root=root)
    check("path: explain_path can target one definition", one["status"],
          "done")
    check("path: targeted definition", one["definition"]["qualname"], "f")


def check_never_executes_or_leaks():
    marker = "/var/tmp/explain-should-not-exist-%d" % os.getpid()
    bomb = textwrap.dedent('''
        import os
        raise SystemExit("boom")
        os.system("touch %s")
        while True:
            pass
    ''' % marker)
    rep = explain.analyze_source(bomb, "bomb.py")
    check("safety: suspicious source still parses", rep["status"], "done")
    check("safety: no marker file was created", os.path.exists(marker), False)
    check("safety: top-level notes are complete",
          [n["category"] for n in rep["line_notes"][:4]],
          ["import", "raise", "call", "loop"])

    secret = "s" * 120
    rep = explain.analyze_source('TOKEN = "%s"\n' % secret, "secret.py")
    dumped = json.dumps(rep)
    check("safety: a long literal is not echoed", secret[:60] in dumped, False)
    check_true("safety: a long literal is described by size",
               any("string constant (120 chars)" in n["text"]
                   for n in rep["line_notes"]), rep["line_notes"])


def check_notes_complete():
    for name in sorted(os.listdir(FIXTURES)):
        if not name.endswith(".py"):
            continue
        src = fixture(name)
        tree, err = D.parse(src)
        check("%s: fixture parses" % name, err, None)
        defs = D.extract(tree, src, name)
        for d in defs:
            stmt_lines = {n.lineno for n, _, _ in D.own_scope(d.node)
                          if isinstance(n, ast.stmt)}
            note_lines = {n["line"] for n in d.line_notes}
            check_true("%s: every statement of %s has a note"
                       % (name, d.qualname), stmt_lines <= note_lines,
                       sorted(stmt_lines - note_lines))
        module_lines = {n.lineno for n, _, _ in D.own_scope(tree)
                        if isinstance(n, ast.stmt)}
        note_lines = {n["line"] for n in D.notes_for(tree)}
        check_true("%s: every module statement has a note" % name,
                   module_lines <= note_lines,
                   sorted(module_lines - note_lines))


def check_match_notes_have_lines():
    src = textwrap.dedent('''\
        def pick(x):
            match x:
                case [a, b]:
                    return a + b
                case {"k": v} if v:
                    return v
                case _:
                    return None
        ''')
    rep = explain.analyze_source(src, "match.py")
    notes = rep["definitions"][0]["line_notes"]
    check("match: a case note exists", len(notes) >= 3, True)
    check("match: every note has a real line",
          [(n["category"], n["line"]) for n in notes
           if n["category"] == "match" and n["line"] <= 0], [])
    check("match: case notes point at their patterns",
          [n["line"] for n in notes
           if n["category"] == "match" and n["depth"] > 0], [3, 5, 7])


def check_shape():
    rep = report("class_hierarchy.py")
    check("shape: report keys", sorted(rep), sorted(
        ["status", "tool", "action", "file", "language", "lines", "module",
         "summary", "complexity", "side_effects", "definitions", "line_notes",
         "limitations"]))
    check("shape: module keys", sorted(rep["module"]),
          ["docstring", "imports", "patterns", "purpose_status"])
    check("shape: summary keys", sorted(rep["summary"]), sorted(
        ["definitions", "classes", "functions", "methods", "nested_functions",
         "async", "generators", "decorated", "closures", "recursive",
         "max_cyclomatic"]))
    for d in rep["definitions"]:
        check_true("shape: %s has every field" % d["qualname"],
                   DEFINITION_KEYS <= set(d), sorted(DEFINITION_KEYS - set(d)))
        check_true("shape: %s controls are counts" % d["qualname"],
                   all(isinstance(v, int) for k, v in
                       d["control_flow"].items() if k.startswith(
                           ("decisions", "branches", "loops", "returns",
                            "awaits", "max_nesting"))))


def check_outline():
    src = fixture("class_hierarchy.py")
    out = explain.outline_source(src, "class_hierarchy.py")
    check("outline: status", out["status"], "done")
    check("outline: base-compatible docstring", out["docstring"],
          "A small class hierarchy: an ABC, a mixin, multiple inheritance, "
          "nesting.")
    check("outline: every class, nested included",
          [c["qualname"] for c in out["classes"]],
          ["Base", "Mixin", "Leaf", "Leaf.Inner"])
    check("outline: methods are functions too",
          [f["qualname"] for f in out["functions"]],
          ["Base.__init__", "Base.render", "Base.make", "Base.clean",
           "Base.label", "Mixin.render", "Leaf.__init__", "Leaf.render",
           "Leaf.Inner.deep"])
    check("outline: class bases", out["classes"][0]["bases"], ["ABC"])
    check("outline: method decorators",
          out["functions"][1]["decorators"], ["abstractmethod"])
    check("outline: signature carries the default",
          out["functions"][6]["signature"],
          "def __init__(self, name: str, tag: str = 'leaf')")
    async_out = explain.outline_source(fixture("async_service.py"),
                                       "async_service.py")
    check("outline: async flag", [f["qualname"] for f in async_out["functions"]
                                  if f["async"]],
          ["Client.__aenter__", "Client.__aexit__", "Client.fetch", "stream"])
    check("outline: imports", async_out["imports"], ["asyncio"])
    broken = explain.outline_source("def broken(:\n", "broken.py")
    check("outline: a syntax error is returned", broken["status"], "error")


def check_definition_explain():
    src = fixture("class_hierarchy.py")
    one = explain.explain_definition(src, "Leaf.Inner.deep")
    check("definition: exact qualname", one["status"], "done")
    check("definition: resolved", one["definition"]["qualname"],
          "Leaf.Inner.deep")
    by_short = explain.explain_definition(src, "deep")
    check("definition: short name resolves", by_short["status"], "done")
    amb = explain.explain_definition(src, "render")
    check("definition: ambiguity is reported", amb["status"], "ambiguous")
    check("definition: every candidate listed", len(amb["candidates"]), 3)
    missing = explain.explain_definition(src, "nothing_here")
    check("definition: not found is reported", missing["status"], "not-found")
    check_true("definition: not found lists what exists",
               len(missing["candidates"]) > 0)
    snip = explain.explain_snippet("def f():\n    return 1\n")
    check("snippet: source text is accepted", snip["status"], "done")
    check("snippet: file is a pseudo name", snip["file"], "<snippet>")


# -- generality: renaming every identifier must not change a structural fact

class _Rename(ast.NodeTransformer):
    def __init__(self, mapping):
        self.m = mapping

    def _r(self, value):
        return self.m.get(value, value)

    def visit_Name(self, node):
        node.id = self._r(node.id)
        return node

    def visit_arg(self, node):
        self.generic_visit(node)
        node.arg = self._r(node.arg)
        return node

    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        node.name = self._r(node.name)
        return node

    def visit_AsyncFunctionDef(self, node):
        self.generic_visit(node)
        node.name = self._r(node.name)
        return node

    def visit_ClassDef(self, node):
        self.generic_visit(node)
        node.name = self._r(node.name)
        return node

    def visit_Global(self, node):
        node.names = [self._r(n) for n in node.names]
        return node

    def visit_Nonlocal(self, node):
        node.names = [self._r(n) for n in node.names]
        return node

    def visit_ExceptHandler(self, node):
        self.generic_visit(node)
        if node.name:
            node.name = self._r(node.name)
        return node

    def visit_Attribute(self, node):
        self.generic_visit(node)
        if node.attr in self.m:
            node.attr = self._r(node.attr)
        return node


def _rename_map(tree):
    keep = {"self", "cls", "super"} | set(dir(__builtins__ if isinstance(
        __builtins__, dict) else __builtins__))
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            names.add(n.id)
        elif isinstance(n, ast.arg):
            names.add(n.arg)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                            ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, ast.Global):
            names.update(n.names)
        elif isinstance(n, ast.Nonlocal):
            names.update(n.names)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            names.add(n.name)
    names -= keep
    return {name: "r%d" % i for i, name in enumerate(sorted(names))}


def _projection(rep):
    rows = []
    for d in rep["definitions"]:
        rows.append((
            d["kind"], d["is_async"], d["is_generator"],
            len(d["params"]), len(d["captures"]), len(d["free_globals"]),
            len(d["nonlocals"]), len(d["bases"]), len(d["keywords"]),
            d["recursion"]["direct"], len(d["recursion"]["mutual"]),
            tuple(sorted(p["name"] for p in d["patterns"])),
            d["complexity"].get("cyclomatic"), d["nesting"],
            d["statements"], tuple(n["category"] for n in d["line_notes"]),
            d["purpose_status"]))
    return {"summary": rep["summary"],
            "module_patterns": rep["module"]["patterns"]["counts"],
            "definitions": rows}


def check_rename_invariance():
    for name in sorted(os.listdir(FIXTURES)):
        if not name.endswith(".py"):
            continue
        src = fixture(name)
        tree, err = D.parse(src)
        if err:
            continue
        mapping = _rename_map(tree)
        renamed_tree = _Rename(mapping).visit(tree)
        ast.fix_missing_locations(renamed_tree)
        renamed = ast.unparse(renamed_tree) + "\n"
        before = _projection(explain.analyze_source(src, name))
        after_rep = explain.analyze_source(renamed, "renamed.py")
        check("%s: renamed source still parses" % name,
              after_rep["status"], "done")
        after = _projection(after_rep)
        check("%s: renaming changes no structural fact" % name,
              after, before)


def check_no_fixture_specific_strings():
    banned = ["fib", "lru_cache", "countdown", "Worker", "Mixin", "Leaf",
              "Box", "bump", "is_even", "dataclass(frozen"]
    sources = {}
    for name in ("definitions.py", "explain.py"):
        with open(os.path.join(HERE, name), encoding="utf-8") as fh:
            sources[name] = fh.read()
    for word in banned:
        hits = [name for name, text in sources.items()
                if re.search(r"\b%s\b" % re.escape(word), text)]
        check("generality: no fixture-specific %r" % word, hits, [])


def main():
    check_corpus_is_complete()
    check_class_hierarchy()
    check_async()
    check_decorators()
    check_generators()
    check_closures()
    check_dataclasses_typing()
    check_recursion()
    check_nested_classes()
    check_general_honesty()
    check_model_hook()
    check_review()
    check_paths()
    check_never_executes_or_leaks()
    check_notes_complete()
    check_match_notes_have_lines()
    check_shape()
    check_outline()
    check_definition_explain()
    check_rename_invariance()
    check_no_fixture_specific_strings()
    total = len(PASS) + len(FAIL)
    print("EXPLAIN-DONE %d/%d" % (len(PASS), total))
    if FAIL:
        print("failed: " + ", ".join(FAIL[:10]))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
