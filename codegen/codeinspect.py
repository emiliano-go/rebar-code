"""Grounded repository inspection behind the code tools.

Every fact here is read from the tree: the AST for structure, the files for
text, and the base checkout's own ``tool_system/rebar_code.py`` for review,
outline and scaffold. Nothing writes prose about a concept it did not parse,
and a component that is missing (a linter, torch, a checkpoint) is reported as
``na`` with the reason instead of being guessed at.

The base is resolved by ``model/rebar_paths.py`` exactly as the model seam
resolves it, so the tools and the model always describe the same checkout.
"""

import ast
import fnmatch
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "model"))

import rebar_paths  # noqa: E402

SKIP_DIRS = {".git", "__pycache__", "node_modules", "venv", ".venv", "build",
             "dist", ".mypy_cache", ".pytest_cache", "site-packages",
             ".ruff_cache"}
MAX_FILE_BYTES = 400_000
MAX_FILES = 2000
MAX_READ_BYTES = 1_000_000
#: A directory outline is a module map, not a dump: enough files to see a
#: package's shape, few enough that one reply stays readable.
MAX_OUTLINE_FILES = 20
#: How much of a file is probed for a NUL byte before it is called binary.
BINARY_PROBE = 8192


# --- the tree ---------------------------------------------------------------

def _skip_dir(name):
    return name in SKIP_DIRS or name.startswith(".")


def walk_files(root, limit=MAX_FILES):
    """Every file under ``root``, sorted, skipping the directories no tool
    should read (VCS, caches, environments). Bounded, because a tool call must
    not walk a home directory."""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not _skip_dir(d))
        for name in sorted(filenames):
            out.append(os.path.join(dirpath, name))
            if len(out) >= limit:
                return out
    return out


def py_files(root, limit=MAX_FILES):
    """The Python files under ``root``, bounded and in a stable order."""
    return [p for p in walk_files(root, limit)
            if p.endswith(".py")
            and _size(p) <= MAX_FILE_BYTES]


def _size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return MAX_FILE_BYTES + 1


def read_source(path):
    """The file as text, bounded; raises OSError like open does."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return fh.read(MAX_READ_BYTES)


def read_text(path):
    """The file decoded as text, or None when it is binary or unreadable.

    A search must not paste a NUL-laden object file into a reply, and the
    first NUL is the cheap, conventional test for binary content.
    """
    try:
        with open(path, "rb") as fh:
            data = fh.read(MAX_READ_BYTES)
    except OSError:
        return None
    if b"\x00" in data[:BINARY_PROBE]:
        return None
    return data.decode("utf-8", "replace")


def bounded(value, low, high, name):
    """An integer argument clamped to ``[low, high]``, refusing non-numbers.

    Clamping a number is a range decision; a value that is not a number at all
    is a caller mistake, and it is named in the error instead of silently
    becoming the default.
    """
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError("%s must be an integer, got %r" % (name, value))
    return max(low, min(high, number))


def rel(path, root):
    """``path`` relative to ``root`` when it is inside it, else absolute."""
    try:
        common = os.path.commonpath([os.path.abspath(path),
                                     os.path.abspath(root)])
    except ValueError:
        return os.path.abspath(path)
    if common != os.path.abspath(root):
        return os.path.abspath(path)
    return os.path.relpath(path, root)


def resolve_target(root, target):
    """The file or directory ``target`` names, or None.

    Relative targets resolve under ``root``; absolute ones are taken as
    given, because a caller may point the tools at another checkout. No
    guessing: a name that matches nothing is a miss, not a first-letter match.
    """
    if not target:
        return None
    text = os.path.expanduser(str(target))
    candidate = text if os.path.isabs(text) else os.path.join(root, text)
    candidate = os.path.abspath(candidate)
    return candidate if os.path.exists(candidate) else None


# --- the base's own tools ---------------------------------------------------

def base_tool_dir():
    """The directory holding the base's tool sources, or ""."""
    path = rebar_paths.base_tool("rebar_code")
    return os.path.dirname(path) if path else ""


def base_module(name):
    """Import a module from the resolved base checkout.

    ``sys.path`` gets the base's tool directory, which is where its modules
    import each other from. A base that moved the tool layer elsewhere is
    still served, because ``rebar_paths.base_tool`` follows it; a base with no
    such module raises ImportError with the checkout named.
    """
    directory = base_tool_dir()
    if not directory:
        raise ImportError(
            "the resolved base checkout (%s) ships no tool_system/%s.py"
            % (rebar_paths.resolved()["path"], name))
    if directory not in sys.path:
        sys.path.insert(0, directory)
    return __import__(name)


# --- structure --------------------------------------------------------------

def _signature(node):
    """``name(args)`` as source, from the AST."""
    return "%s(%s)" % (node.name, ast.unparse(node.args))


def _span(node):
    return (getattr(node, "end_lineno", 0) or node.lineno) - node.lineno + 1


def _first_line(text, limit=120):
    line = (text or "").strip().splitlines()
    return line[0][:limit] if line else ""


def module_facts(path, root, tree=None, text=None):
    """What the parser sees in one module: docstring, imports, classes, defs.

    No summary is written; every entry carries the line it came from so a
    reader can open the file at that line.
    """
    text = read_source(path) if text is None else text
    tree = ast.parse(text) if tree is None else tree
    imports = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            imports += [(alias.asname or alias.name).split(".")[0]
                        for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            imports += [alias.asname or alias.name for alias in node.names]
    classes, functions = [], []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            classes.append({
                "name": node.name, "line": node.lineno, "span": _span(node),
                "docstring": _first_line(ast.get_docstring(node)),
                "methods": [{"name": child.name, "line": child.lineno,
                             "signature": _signature(child)}
                            for child in node.body
                            if isinstance(child, (ast.FunctionDef,
                                                  ast.AsyncFunctionDef))][:20],
            })
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append({
                "name": node.name, "line": node.lineno, "span": _span(node),
                "signature": _signature(node),
                "docstring": _first_line(ast.get_docstring(node)),
            })
    return {"file": rel(path, root),
            "lines": len(text.splitlines()),
            "bytes": len(text.encode("utf-8")),
            "docstring": (ast.get_docstring(tree) or "").strip(),
            "imports": sorted(set(imports))[:40],
            "classes": classes[:20],
            "functions": functions[:40]}


def _named_definitions(node, prefix=""):
    """Yield ``(qualified_name, node)`` for every definition, nested included."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                              ast.ClassDef)):
            name = "%s.%s" % (prefix, child.name) if prefix else child.name
            yield name, child
            yield from _named_definitions(child, name)
        else:
            yield from _named_definitions(child, prefix)


def _find_symbol(tree, symbol):
    """The definition named ``symbol`` (``Class.method`` or ``name``), or None.

    A qualified name is matched against the nesting, so ``Ctl.handle`` finds
    the method; a bare name matches the first definition of that name.
    """
    want = symbol.strip()
    fallback = None
    for name, node in _named_definitions(tree):
        if name == want:
            return node
        if fallback is None and node.name == want:
            fallback = node
    return fallback


def _dotted(node):
    """``os.path.join`` from an Attribute chain, ``f`` from a Name."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    elif isinstance(node, ast.Call):
        parts.append(_dotted(node.func))
    return ".".join(reversed([p for p in parts if p]))


def _enclosing(tree):
    """Map every node to the name of the function that encloses it."""
    out = {}

    def visit(node, owner):
        for child in ast.iter_child_nodes(node):
            name = owner
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                  ast.ClassDef)):
                name = child.name
            out[child] = name
            visit(child, name)

    visit(tree, "")
    return out


CALLER_SCAN_FILES = 500


def _callers(root, name, scope, limit=20):
    """Where ``name`` is called under ``scope``, with the enclosing function.

    AST, not text: a comment or a string naming it is not a caller. Bounded by
    ``CALLER_SCAN_FILES`` files scanned and ``limit`` hits reported, and the
    second return value says a bound was reached: a silent cap reads as
    "these are all the call sites".

    A call is matched on the last dotted segment, because ``store.get`` may
    be the only way to reach a method named ``get``; each row keeps the whole
    callee and whether that was an exact or a suffix match, so a same-named
    method on another object is visible rather than silently counted.
    """
    hits, scanned = [], 0
    for path in py_files(scope, limit=CALLER_SCAN_FILES):
        scanned += 1
        try:
            tree = ast.parse(read_source(path))
        except (OSError, SyntaxError, ValueError):
            continue
        owners = _enclosing(tree)
        seen = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            callee = _dotted(node.func)
            if callee.split(".")[-1] != name:
                continue
            if (node.lineno, callee) in seen:  # two calls on one line
                continue
            seen.add((node.lineno, callee))
            hits.append({"file": rel(path, root), "line": node.lineno,
                         "in": owners.get(node, ""), "callee": callee,
                         "match": "exact" if callee == name else "suffix"})
            if len(hits) >= limit:
                return hits, True
    return hits, scanned >= CALLER_SCAN_FILES


def _definition_index(root, scope, limit=MAX_FILES):
    """The first definition of every name under ``scope``, by name."""
    index = {}
    for path in py_files(scope, limit=limit):
        try:
            tree = ast.parse(read_source(path))
        except (OSError, SyntaxError, ValueError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef)):
                index.setdefault(node.name, {
                    "name": node.name, "file": rel(path, root),
                    "line": node.lineno,
                    "kind": type(node).__name__})
    return index


def symbol_facts(node, path, root, tree, scope):
    """Everything the AST says about one definition, plus its repo ties."""
    calls = sorted({_dotted(sub.func) for sub in ast.walk(node)
                    if isinstance(sub, ast.Call) and _dotted(sub.func)})
    body = list(getattr(node, "body", []))
    if body and isinstance(body[0], ast.Expr) \
            and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        body = body[1:]  # the docstring is reported as ``docstring``
    statements = [{"kind": type(stmt).__name__, "line": stmt.lineno,
                   "text": ast.unparse(stmt).splitlines()[0][:100]}
                  for stmt in body][:40]
    short = node.name
    definitions = _definition_index(root, scope)
    callees = [definitions[c.split(".")[-1]] for c in calls
               if c.split(".")[-1] in definitions][:20]
    callers, callers_truncated = _callers(root, short, scope)
    return {
        "name": node.name,
        "kind": type(node).__name__,
        "signature": _signature(node) if not isinstance(node, ast.ClassDef)
        else "class %s" % node.name,
        "line": node.lineno,
        "span": _span(node),
        "decorators": [ast.unparse(d) for d in node.decorator_list][:10],
        "docstring": (ast.get_docstring(node) or "").strip(),
        "statements": statements,
        "calls": calls[:40],
        "callees_defined_in_repo": callees,
        "callers": callers,
        "callers_truncated": callers_truncated,
    }


def explain(root, target, symbol="", scope=""):
    """A file's structure, and one symbol's facts when a name is given.

    The reply is a dictionary of parsed facts, never a paragraph: a caller
    reads ``functions[i].signature`` instead of parsing a sentence.
    """
    root = os.path.abspath(root)
    path = resolve_target(root, target)
    if path is None:
        return {"status": "na", "reason": "no_target",
                "detail": "no file or directory at %r under %s"
                          % (target, root)}
    if os.path.isdir(path):
        return {"status": "na", "reason": "not_a_file",
                "detail": "%s is a directory; explain takes one file"
                          % rel(path, root)}
    try:
        text = read_source(path)
        tree = ast.parse(text)
    except SyntaxError as exc:
        # This tool parses Python. A .js/.sql/.sh file is not "unreadable";
        # it is a language this tool does not parse, and the caller should
        # be pointed at the tools that do read it.
        hint = ("" if path.endswith(".py") else
                "; this tool parses Python only - use code_outline or "
                "code_search for other languages")
        return {"status": "na", "reason": "unreadable",
                "detail": "%s: %s%s" % (rel(path, root), exc, hint)}
    except (OSError, ValueError) as exc:
        return {"status": "na", "reason": "unreadable",
                "detail": "%s: %s" % (rel(path, root), exc)}
    facts = module_facts(path, root, tree=tree, text=text)
    if scope:
        # scope is a path like target: relative names resolve under the
        # repository, not under whatever directory the server was started in,
        # and a scope that resolves to nothing is said rather than silently
        # replaced by the target's directory.
        scan = resolve_target(root, scope)
        if scan is None or not os.path.isdir(scan):
            facts.update({"status": "na", "reason": "no_scope",
                          "detail": "no directory at %r under %s"
                                    % (scope, root)})
            return facts
    else:
        scan = os.path.dirname(path)
    facts["scope"] = rel(scan, root)
    if symbol:
        found = _find_symbol(tree, symbol)
        if found is None:
            facts.update({"status": "na", "reason": "no_symbol",
                          "detail": "no definition named %r in %s"
                                    % (symbol, facts["file"])})
            return facts
        facts["symbol"] = symbol_facts(found, path, root, tree, scan)
    facts["status"] = "done"
    return facts


# --- search and symbols -----------------------------------------------------

def _matches_glob(pattern, relpath):
    """Whether a repository-relative path matches a caller's glob.

    A pattern without a separator matches the basename, so ``*.py`` means
    every Python file anywhere rather than only the ones at the top.
    """
    if "/" in pattern:
        return fnmatch.fnmatch(relpath, pattern)
    return fnmatch.fnmatch(os.path.basename(relpath), pattern)


def _occurrences(line, needle, pattern):
    """The columns where the query starts in one line."""
    if pattern is not None:
        return [match.start() for match in pattern.finditer(line)]
    columns, start = [], 0
    while needle:
        found = line.find(needle, start)
        if found < 0:
            break
        columns.append(found)
        start = found + max(1, len(needle))
    return columns


def _search_file(path, relpath, needle, pattern, fold, context, budget):
    """Matches in one file, up to ``budget``: ``(rows, cut)``.

    ``rows`` is None when the file is binary or unreadable, so the caller can
    count it as skipped rather than as searched-and-empty. ``cut`` says the
    budget was reached inside this file, which is the only honest way to stop
    early: a silent stop reads as "no more matches".
    """
    text = read_text(path)
    if text is None:
        return None, False
    rows, lines = [], text.splitlines()
    for number, line in enumerate(lines, 1):
        haystack = line.lower() if fold else line
        for column in _occurrences(haystack, needle, pattern):
            row = {"file": relpath, "line": number, "column": column + 1,
                   "text": line[:400]}
            if context:
                row["before"] = lines[max(0, number - 1 - context):number - 1]
                row["after"] = lines[number:number + context]
            rows.append(row)
            if len(rows) >= budget:
                return rows, True
    return rows, False


def search(root, query, target="", regex=False, case_sensitive=True,
           glob="", context=0, max_results=50):
    """Text or regular-expression matches in a file or under a tree.

    Every file is read as text with a binary probe, so the reply never
    carries an object file; the walk is the same bounded, skip-listed one the
    other tools use. ``max_results`` caps the match list and ``truncated``
    says the cap was reached, because a silent cap reads as "that was all".
    """
    root = os.path.abspath(root)
    if not isinstance(query, str) or not query:
        return {"status": "na", "reason": "empty_query",
                "detail": "query must be a non-empty string"}
    path = resolve_target(root, target) if target else root
    if path is None:
        return {"status": "na", "reason": "no_target",
                "detail": "no file or directory at %r under %s"
                          % (target, root)}
    context = bounded(context, 0, 3, "context")
    max_results = bounded(max_results, 1, 500, "max_results")
    if glob and not isinstance(glob, str):
        raise ValueError("glob must be a string, got %r" % (glob,))
    pattern = None
    if regex:
        try:
            pattern = re.compile(
                query, 0 if case_sensitive else re.IGNORECASE)
        except re.error as exc:
            return {"status": "na", "reason": "bad_pattern",
                    "detail": "%r is not a valid regex: %s" % (query, exc)}
    needle = query if case_sensitive else query.lower()
    fold = not case_sensitive and pattern is None
    files = [path] if os.path.isfile(path) else walk_files(path)
    matches, files_scanned, files_matched, skipped = [], 0, 0, 0
    truncated = False
    for one in files:
        relpath = rel(one, root)
        if glob and not _matches_glob(glob, relpath):
            continue
        if _size(one) > MAX_FILE_BYTES:
            skipped += 1
            continue
        rows, cut = _search_file(one, relpath, needle, pattern, fold,
                                 context, max_results - len(matches))
        if rows is None:
            skipped += 1
            continue
        files_scanned += 1
        if rows:
            files_matched += 1
            matches += rows
        if cut:
            truncated = True
            break
    return {"status": "done", "root": root, "target": rel(path, root),
            "query": query, "regex": bool(regex),
            "case_sensitive": bool(case_sensitive), "glob": glob,
            "matches": matches, "total_matches": len(matches),
            "files_scanned": files_scanned, "files_matched": files_matched,
            "skipped_files": skipped, "truncated": truncated}


def _definitions_named(tree, name):
    """Every definition in one module that the caller's name selects.

    ``name`` is a bare name (matches any definition with it, methods
    included) or a qualified one (``Class.method``), matched against the
    nesting the parser recorded.
    """
    out = []
    for qualname, node in _named_definitions(tree):
        if qualname == name or node.name == name \
                or qualname.endswith("." + name):
            out.append((qualname, node))
    return out


def _symbol_definitions(tree, name, limit):
    """Matching definitions in one module, capped at ``limit``."""
    rows = []
    for qualname, node in _definitions_named(tree, name):
        rows.append({
            "qualname": qualname, "name": node.name,
            "kind": type(node).__name__, "line": node.lineno,
            "signature": (_signature(node)
                          if not isinstance(node, ast.ClassDef)
                          else "class %s" % node.name)})
        if len(rows) >= limit:
            break
    return rows


def _symbol_callers(tree, short, relpath, limit):
    """Call sites of ``short`` in one module, capped at ``limit``."""
    rows, owners = [], None
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call)
                and _dotted(node.func).split(".")[-1] == short):
            continue
        if owners is None:
            owners = _enclosing(tree)
        rows.append({"file": relpath, "line": node.lineno,
                     "in": owners.get(node, "")})
        if len(rows) >= limit:
            break
    return rows


def symbols(root, name, target="", scope="", limit=20):
    """Definitions of ``name`` and the call sites that reach it.

    One parse per file answers both questions, so a lookup costs one walk of
    the scope rather than two. Both lists are capped by ``limit`` and
    ``truncated`` says a cap was hit; the scope is a path relative to the
    repository or absolute, like every other target.
    """
    root = os.path.abspath(root)
    if not isinstance(name, str) or not name.strip():
        return {"status": "na", "reason": "empty_name",
                "detail": "name must be a non-empty string"}
    name = name.strip()
    path = resolve_target(root, target) if target else root
    if path is None:
        return {"status": "na", "reason": "no_target",
                "detail": "no file or directory at %r under %s"
                          % (target, root)}
    scan = resolve_target(root, scope) if scope else (
        path if os.path.isdir(path) else os.path.dirname(path))
    if scan is None or not os.path.isdir(scan):
        return {"status": "na", "reason": "no_scope",
                "detail": "no directory at %r under %s" % (scope, root)}
    limit = bounded(limit, 1, 200, "limit")
    short = name.split(".")[-1]
    definitions, callers = [], []
    files_scanned = 0
    truncated = False
    for one in py_files(scan):
        try:
            tree = ast.parse(read_source(one))
        except (OSError, SyntaxError, ValueError):
            continue
        files_scanned += 1
        if len(definitions) < limit:
            rows = _symbol_definitions(tree, name, limit - len(definitions))
            for row in rows:
                row["file"] = rel(one, root)
            definitions += rows
            truncated = truncated or len(definitions) >= limit
        if len(callers) < limit:
            callers += _symbol_callers(tree, short, rel(one, root),
                                       limit - len(callers))
            truncated = truncated or len(callers) >= limit
        if len(definitions) >= limit and len(callers) >= limit:
            break
    return {"status": "done", "name": name, "root": root,
            "scope": rel(scan, root), "definitions": definitions,
            "callers": callers, "files_scanned": files_scanned,
            "truncated": truncated}


# --- generation -------------------------------------------------------------

def _model_ready(ckpt="", gate_ckpt="", index=""):
    """Whether the branch's generation path can run, and why not when it cannot.

    Torch, the checkpoint and the retrieval index are three separate
    components, and each missing one is named: a bare "unavailable" would
    hide which install step is actually owed.
    """
    try:
        import torch  # noqa: F401
    except Exception as exc:
        return False, "torch is not installed (%s); codegen/setup.py reports " \
                      "what a clone needs" % type(exc).__name__
    path = ckpt or rebar_paths.ckpt()
    if not os.path.exists(path):
        return False, "checkpoint missing at %s" % path
    gate = gate_ckpt or rebar_paths.ckpt("rebar8_copygate2.pt")
    if not os.path.exists(gate):
        return False, "copy gate checkpoint missing at %s" % gate
    index_dir = index or os.path.join(rebar_paths.data_root(), "plain", "fa-full")
    if not os.path.isdir(index_dir):
        return False, "retrieval index missing at %s" % index_dir
    return True, ""


def _model_session(ckpt, gate_ckpt, index, dev):
    """Load the model, gate and index once for a batch of shapes."""
    import slot_editor
    from core import load_gate, load_model
    from obindex import ByteIndexV2, prefill_v2

    slot_editor.dev = dev
    model, _ck = load_model(ckpt or rebar_paths.ckpt(), dev=dev)
    gate = load_gate(model, gate_ckpt or None)
    emb = model.emb.weight.detach()
    bidx = ByteIndexV2(table_bits=20, k=8, cands=16, ctx=16, device=dev)
    windows = prefill_v2(model, bidx, index or os.path.join(
        rebar_paths.data_root(), "plain", "fa-full"), batch=8, reverse=True)
    return {"model": model, "gate": gate, "emb": emb, "index": bidx,
            "windows": windows}


def _fill_shape(shape, slots, session):
    """Fill a shape's structure slots through the branch's measured path."""
    import shapegen
    import slot_editor

    fills, detail = [], []
    for slot in slots:
        prompt = shapegen.condition(shape, slot, fills)
        got = slot_editor.gen_span(session["model"], session["gate"],
                                   session["emb"], session["index"],
                                   prompt.encode("utf-8"), stop=b"\n",
                                   maxlen=slot.maxlen, gforce=slot.gforce)
        replacement = got.decode("utf-8", "replace").rstrip("\n").strip()
        fills.append((slot, replacement))
        detail.append({"slot": slot.text, "gen": replacement,
                       "same": replacement == slot.text})
    assembled = shapegen.assemble(shape, fills)
    return {"fills": detail, "assembled": assembled,
            "gates": shapegen.grade(shape.source, assembled)}


def generate(root, target="", limit=3, use_model=False, ckpt="", gate_ckpt="",
             index="", dev="cpu"):
    """Plan (and, with a model, fill) substitutions for shapes in a tree.

    Without a model the reply is still real work: the shapes discovered, the
    ticket each one gets, the slots derived from its own statements, and
    ``gates`` is null with the reason. With one, each shape is filled and
    graded on the same ladder ``shapegen`` measures.
    """
    import shapegen

    root = os.path.abspath(root)
    path = resolve_target(root, target) if target else root
    if path is None:
        return {"status": "na", "reason": "no_target",
                "detail": "no file or directory at %r under %s"
                          % (target, root)}
    search = [path]
    shapes, skipped = shapegen.discover(search)
    eligible = [s for s in shapes
                if 1 <= len(s.nodes) <= 12][:bounded(limit, 1, 50, "limit")]
    ready, reason = (_model_ready(ckpt, gate_ckpt, index) if use_model
                     else (False, "not requested; pass use_model=true to fill"))
    session = None
    if use_model and ready:
        try:
            session = _model_session(ckpt, gate_ckpt, index, dev)
        except Exception as exc:  # a missing component is a reply, not a crash
            ready, reason = False, "%s: %s" % (type(exc).__name__, exc)
    rows, stats = [], {"shapes": len(shapes), "eligible": len(eligible),
                       "filled": 0, "structure": 0, "literal": 0,
                       "exact": 0, "unchanged": 0}
    for shape in eligible:
        slots = shapegen.slots_for(shape)
        row = {"shape": shape.summary(), "ticket": shapegen.ticket_for(shape),
               "slots": [{"text": s.text, "maxlen": s.maxlen} for s in slots],
               "fills": [], "assembled": shape.source, "gates": None,
               "model": {"status": "done" if session else "na",
                         "reason": reason}}
        if session and slots:
            filled = _fill_shape(shape, slots, session)
            row.update(filled)
            stats["filled"] += 1
            stats["unchanged"] += sum(1 for d in filled["fills"] if d["same"])
            for key in ("structure", "literal", "exact"):
                stats[key] += 1 if filled["gates"][key] else 0
            row["model"] = {"status": "done", "reason": ""}
        rows.append(row)
    return {"status": "done", "root": root, "target": rel(path, root),
            "skipped_files": skipped, "shapes": rows, "stats": stats,
            "model": {"status": "done" if session else "na",
                      "reason": reason,
                      "checkpoint": ckpt or rebar_paths.ckpt(),
                      "index": index or os.path.join(rebar_paths.data_root(),
                                                     "plain", "fa-full")}}


# --- review, outline, scaffold ----------------------------------------------

def _base_rebar_code():
    return base_module("rebar_code")


#: The base names its engine functions in ``engines_na``; a reader wants the
#: engine, not the private function that wraps it.
ENGINE_LABELS = {"ruff_findings": "ruff", "pyflakes_findings": "pyflakes"}


def _ruff_works():
    """Whether the ruff on PATH actually starts, and why not when it does not.

    ``shutil.which`` finds a shim that may belong to another interpreter (a
    pyenv version without ruff), and the base's whole-tree review turns that
    failed run into an empty finding list, which reads as a clean tree.
    Checking here keeps a broken engine from being reported as zero findings.
    """
    exe = shutil.which("ruff")
    if not exe:
        return False, "ruff is not installed"
    try:
        done = subprocess.run([exe, "--version"], capture_output=True,
                              text=True, timeout=20)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, "ruff could not start: %s" % exc
    if done.returncode != 0:
        tail = (done.stderr or done.stdout or "").strip().splitlines()
        return False, "ruff does not run: %s" % (
            tail[-1] if tail else "exit %d" % done.returncode)
    return True, ""


def _total_lines(files, limit=400):
    """Lines across the files the base would review, bounded like it is."""
    total = 0
    for one in files[:limit]:
        try:
            total += len(read_source(one).splitlines())
        except OSError:
            continue
    return total


def _review_honesty(got, files=None):
    """Make a review's verdict mean what it says.

    Three lies are possible in the base's payload, and each is corrected
    here rather than in the pinned checkout: an engine function name instead
    of an engine name, ``clean`` when no engine ran at all (or the file type
    has no engine), and ``lines`` meaning "python files" in tree mode.
    """
    if not isinstance(got, dict):
        return got
    got["engines_na"] = sorted({ENGINE_LABELS.get(name, name)
                                for name in got.get("engines_na") or []})
    if got.get("status") != "done":
        return got
    if "no-engine" in got["engines_na"]:
        got.update({"status": "na", "reason": "unsupported_type",
                    "detail": "no review engine for %r files"
                              % (got.get("ext") or "this")})
        got["clean"] = False
        return got
    if files is not None:
        got["files"] = len(files)
        got["lines"] = _total_lines(files)
    if not got.get("findings") and got["engines_na"]:
        got["clean"] = False
        got["reason"] = "engines_unavailable"
        got["detail"] = ("no finding, but these engines did not run: %s"
                         % ", ".join(got["engines_na"]))
    return got


def review(root, target, mode="lint"):
    """The base's review handler over a disk target or a whole tree."""
    if mode not in ("lint", "security"):
        return {"status": "na", "reason": "bad_mode",
                "detail": "mode must be lint or security, got %r" % (mode,)}
    root = os.path.abspath(root)
    path = resolve_target(root, target) if target else None
    if path is None:
        return {"status": "na", "reason": "no_target",
                "detail": "no file or directory at %r under %s"
                          % (target, root)}
    security = mode == "security"
    files = None
    if os.path.isdir(path):
        ok, why = _ruff_works()
        if not ok:
            return {"status": "na", "reason": "no_tool",
                    "detail": why + " - whole-tree review needs it"}
        files = py_files(path)
        text = "review code" + (" for security" if security else "")
    else:
        text = ("review %s for security" if security else "review %s") % path
    got = _base_rebar_code().review(files or [], text)
    if got is None:
        return {"status": "na", "reason": "not_a_review_command",
                "detail": text}
    return _review_honesty(got, files)


def outline(root, target):
    """The base's outline handler: structure as the parser sees it."""
    root = os.path.abspath(root)
    path = resolve_target(root, target) if target else None
    if path is None:
        return {"status": "na", "reason": "no_target",
                "detail": "no file or directory at %r under %s"
                          % (target, root)}
    if os.path.isdir(path):
        return _outline_tree(root, path)
    got = _base_rebar_code().outline([path], "outline %s" % path)
    if got is None:
        return {"status": "na", "reason": "not_an_outline_command",
                "detail": path}
    return got


def _outline_tree(root, path):
    """Outline every Python file under ``path`` as one module map.

    A caller onboarding a repository asks "what is in this package", not
    "what is in this one file", so a directory target answers with one row
    per file. Rows are repo-relative to the outlined tree (the repository
    being onboarded), sorted, and bounded: ``truncated`` says when the cap
    left files out instead of silently dropping them.
    """
    files = py_files(path, MAX_OUTLINE_FILES)
    if not files:
        return {"status": "na", "reason": "no_files",
                "detail": "no Python files under %s" % rel(path, root)}
    rows = []
    for f in files:
        got = _base_rebar_code().outline([f], "outline %s" % f)
        if got is None or got.get("status") != "done":
            continue
        got.pop("presentation", None)
        got["file"] = rel(f, path)
        rows.append(got)
    if not rows:
        return {"status": "na", "reason": "not_an_outline_command",
                "detail": rel(path, root)}
    rows.sort(key=lambda row: row.get("file") or "")
    return {"status": "done", "tool": "outline", "action": "outline_tree",
            "file": rel(path, root), "files": rows,
            "files_outlined": len(rows),
            "lines": sum(row.get("lines") or 0 for row in rows),
            "truncated": len(files) >= MAX_OUTLINE_FILES,
            "classes": [], "functions": []}


def scaffold(root, instruction, template_root=""):
    """The base's CEGIS scaffold over a template tree on disk.

    ``instruction`` is the base's own grammar, ``scaffold <new> from <tree>``;
    ``template_root`` is the tree those names resolve under (the repository by
    default). Nothing is invented when the tree or the command is missing.
    """
    root = os.path.abspath(root)
    trees = os.path.abspath(template_root) if template_root else root
    if not os.path.isdir(trees):
        return {"status": "na", "reason": "no_template_root",
                "detail": "%s is not a directory" % trees}
    files = walk_files(trees)
    if not files:
        return {"status": "na", "reason": "no_templates",
                "detail": "no files under %s" % trees}
    got = _base_rebar_code().scaffold_cegis(files, instruction)
    if got is None:
        return {"status": "na", "reason": "not_a_scaffold_command",
                "detail": instruction}
    return got


# --- git --------------------------------------------------------------------

GIT_ACTIONS = ("status", "diff", "log", "show")
MAX_GIT_BYTES = 64_000
#: A revision name, not an option: no leading dash, no revision:path syntax,
#: so a caller cannot smuggle a flag or an arbitrary file read into argv.
_REVISION = re.compile(r"^[A-Za-z0-9_./~^@{}-]+$")


def _repo_path(root, path):
    """``path`` as a repository-relative pathspec, or "" when not given.

    Absolute paths are accepted only inside ``root``: a git query is about
    this repository, and a pathspec is not a door to the rest of the disk.
    """
    if not path:
        return ""
    text = os.path.expanduser(str(path))
    target = os.path.abspath(text if os.path.isabs(text)
                            else os.path.join(root, text))
    try:
        inside = os.path.commonpath([root, target]) == root
    except ValueError:
        inside = False
    if not inside:
        raise ValueError("path is outside the repository: %r" % (path,))
    return os.path.relpath(target, root)


def _revision(value):
    """A revision argument that can only be a revision."""
    if not value:
        return ""
    if not isinstance(value, str) or value.startswith("-") \
            or not _REVISION.match(value):
        raise ValueError("not a revision name: %r" % (value,))
    return value


def git(root, action="status", path="", rev="", staged=False, limit=10,
        stat=False):
    """One read-only git query in a repository, with bounded output.

    The argv is built here from a closed set of actions, so nothing a caller
    sends becomes a git option, and no action can write: there is no add,
    commit, checkout or push. ``argv`` is in the reply, because a diff that
    surprised its reader should show what was actually asked.
    """
    root = os.path.abspath(root)
    if action not in GIT_ACTIONS:
        return {"status": "na", "reason": "bad_action",
                "detail": "action must be one of %s"
                          % ", ".join(GIT_ACTIONS)}
    if not shutil.which("git"):
        return {"status": "na", "reason": "no_tool",
                "detail": "git is not installed"}
    try:
        argv = _git_argv(action, _repo_path(root, path), _revision(rev),
                         bool(staged), bounded(limit, 1, 100, "limit"),
                         bool(stat))
    except ValueError as exc:
        return {"status": "na", "reason": "bad_argument", "detail": str(exc)}
    try:
        done = subprocess.run(
            ["git", "-C", root, "--no-pager", "-c", "core.pager=cat"]
            + argv, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"status": "na", "reason": "git_failed", "detail": str(exc)}
    stdout, stderr = done.stdout or "", done.stderr or ""
    truncated = (len(stdout) > MAX_GIT_BYTES
                 or len(stderr) > MAX_GIT_BYTES)
    if done.returncode != 0 and "not a git repository" in stderr:
        return {"status": "na", "reason": "not_a_repository",
                "detail": stderr.strip().splitlines()[0][:200]}
    return {"status": "done", "action": action, "root": root, "argv": argv,
            "exit_code": done.returncode, "stdout": stdout[:MAX_GIT_BYTES],
            "stderr": stderr[:MAX_GIT_BYTES], "truncated": truncated}


def _git_argv(action, path, rev, staged, limit, stat):
    """The git arguments for one action, from validated parts only."""
    pathspec = ["--", path] if path else []
    if action == "status":
        return ["status", "--short", "--branch"] + pathspec
    if action == "diff":
        argv = ["diff", "--no-ext-diff", "--no-color", "-U3"]
        if staged:
            argv.append("--cached")
        if rev:
            argv.append(rev)
        return argv + pathspec
    if action == "log":
        return (["log", "--no-color", "--oneline", "-n", str(limit)]
                + ([rev] if rev else []) + pathspec)
    argv = ["show", "--no-color", "--no-ext-diff"]
    if stat:
        argv.append("--stat")
    return argv + [rev or "HEAD"] + pathspec
