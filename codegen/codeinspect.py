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
import builtins
import fnmatch
import importlib.util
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


def _import_map(tree):
    """Map locally bound import names to ``(module, orig_name)``."""
    mapping = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".")[0]
                mapping[local] = (alias.name, "")
        elif isinstance(node, ast.ImportFrom):
            mod = "." * (node.level or 0) + (node.module or "")
            for alias in node.names:
                if alias.name == "*":
                    continue
                local = alias.asname or alias.name
                mapping[local] = (mod, alias.name)
    return mapping


def _module_assigns(tree):
    """Top-level ``name = expr`` bindings: ``{name: (line, value_node)}``."""
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name):
            out.setdefault(node.targets[0].id, (node.lineno, node.value))
        elif isinstance(node, ast.AnnAssign) \
                and isinstance(node.target, ast.Name) and node.value is not None:
            out.setdefault(node.target.id, (node.lineno, node.value))
    return out


def _find_module_file(mod_name, base_dir=""):
    """Locate a Python module's ``.py`` file statically, local or installed."""
    if not mod_name:
        return None
    if mod_name.startswith(".") and base_dir:
        dots = len(mod_name) - len(mod_name.lstrip("."))
        rest = mod_name[dots:]
        cur = base_dir
        for _ in range(dots - 1):
            cur = os.path.dirname(cur)
        parts = rest.split(".") if rest else []
        cand = os.path.join(cur, *parts)
        for p in (cand + ".py", os.path.join(cand, "__init__.py")):
            if os.path.isfile(p):
                return p
        return None
    if base_dir:
        cand = os.path.join(base_dir, *mod_name.split("."))
        for p in (cand + ".py", os.path.join(cand, "__init__.py")):
            if os.path.isfile(p):
                return p
    try:
        spec = importlib.util.find_spec(mod_name)
    except (ImportError, ValueError, ModuleNotFoundError, AttributeError):
        return None
    if spec and spec.origin and spec.origin.endswith(".py") \
            and os.path.isfile(spec.origin):
        return spec.origin
    return None


def _resolve_module_symbol(mod_name, attr_name="", base_dir="", depth=2):
    """Resolve ``mod_name`` (and optional ``attr_name``) via static AST."""
    path = _find_module_file(mod_name, base_dir=base_dir)
    if not path:
        return None
    try:
        mod_tree = ast.parse(read_source(path))
    except (OSError, SyntaxError, ValueError):
        return None
    if not attr_name:
        return {"symbol": mod_name, "module": mod_name, "kind": "module",
                "signature": "module %s" % mod_name, "file": path, "line": 1,
                "docstring": (ast.get_docstring(mod_tree) or "").strip()[:400]}
    found = _find_symbol(mod_tree, attr_name)
    if found is not None:
        sig = (_signature(found) if not isinstance(found, ast.ClassDef)
               else "class %s" % found.name)
        return {"symbol": "%s.%s" % (mod_name, attr_name), "module": mod_name,
                "kind": type(found).__name__, "signature": sig,
                "file": path, "line": found.lineno,
                "docstring": (ast.get_docstring(found) or "").strip()[:400]}
    if "." in attr_name:
        cls_name, meth_name = attr_name.split(".", 1)
        cls_node = _find_symbol(mod_tree, cls_name)
        if isinstance(cls_node, ast.ClassDef):
            for base in cls_node.bases:
                base_name = _dotted(base).split(".")[-1]
                inherited = _find_symbol(mod_tree, "%s.%s" % (base_name, meth_name))
                if inherited is not None:
                    return {"symbol": "%s.%s" % (mod_name, attr_name),
                            "module": mod_name,
                            "kind": type(inherited).__name__,
                            "signature": _signature(inherited),
                            "file": path, "line": inherited.lineno,
                            "docstring": (ast.get_docstring(inherited) or "").strip()[:400]}
    if depth > 0:
        head = attr_name.split(".")[0]
        tail = attr_name[len(head):]
        imports = _import_map(mod_tree)
        if head in imports:
            sub_mod, orig = imports[head]
            if sub_mod.startswith("."):
                pkg_dir = os.path.dirname(path)
                sub_path = _find_module_file(sub_mod, base_dir=pkg_dir)
                if sub_path:
                    return _resolve_module_symbol(
                        sub_mod, (orig + tail) if orig else tail.lstrip("."),
                        base_dir=pkg_dir, depth=depth - 1)
            elif sub_mod:
                return _resolve_module_symbol(
                    sub_mod, (orig + tail) if orig else tail.lstrip("."),
                    base_dir=os.path.dirname(path), depth=depth - 1)
    return None


def _explain_expression(tree, path, root, scope, symbol):
    """Explain a Python expression, call, decorator, or imported symbol."""
    raw = symbol.strip()
    is_decorator = raw.startswith("@")
    clean = raw[1:].strip() if is_decorator else raw
    try:
        expr_tree = ast.parse(clean, mode="eval")
    except SyntaxError:
        return None
    expr = expr_tree.body
    unparsed = ast.unparse(expr)
    relpath = rel(path, root)
    base_dir = os.path.dirname(path)
    imports = _import_map(tree)
    assigns = _module_assigns(tree)
    definitions = _definition_index(root, scope)
    owners = _enclosing(tree)

    occurrences = []
    for node in ast.walk(tree):
        if isinstance(node, ast.expr) and type(node) is type(expr):
            try:
                if ast.unparse(node) == unparsed:
                    occurrences.append({
                        "file": relpath, "line": getattr(node, "lineno", 0),
                        "in": owners.get(node, "")})
            except Exception:
                continue

    resolved, seen_keys = [], set()

    def add_resolved(key, item):
        if item and key not in seen_keys:
            seen_keys.add(key)
            resolved.append(item)

    def resolve_name(name, attr=""):
        local = _find_symbol(tree, "%s.%s" % (name, attr) if attr else name)
        if local is not None:
            sig = (_signature(local) if not isinstance(local, ast.ClassDef)
                   else "class %s" % local.name)
            add_resolved((name, attr), {
                "symbol": "%s.%s" % (name, attr) if attr else name,
                "kind": type(local).__name__, "signature": sig,
                "file": relpath, "line": local.lineno,
                "docstring": (ast.get_docstring(local) or "").strip()[:400]})
            return
        if name in assigns:
            aline, aval = assigns[name]
            rhs = ast.unparse(aval)[:100]
            if not attr:
                add_resolved((name, ""), {
                    "symbol": name, "kind": "Assign",
                    "signature": "%s = %s" % (name, rhs),
                    "file": relpath, "line": aline, "docstring": ""})
            if isinstance(aval, ast.Call):
                ctor = _dotted(aval.func).split(".")[0]
                if ctor in imports:
                    mod, orig = imports[ctor]
                    target_attr = ("%s.%s" % (orig, attr)) if (orig and attr) else (orig or attr)
                    add_resolved((name, attr or ctor),
                                 _resolve_module_symbol(mod, target_attr, base_dir=base_dir))
        if name in imports:
            mod, orig = imports[name]
            if orig and attr:
                target_attr = "%s.%s" % (orig, attr)
            elif orig:
                target_attr = orig
            else:
                target_attr = attr
            info = _resolve_module_symbol(mod, target_attr, base_dir=base_dir)
            if info:
                add_resolved((name, attr), info)
            else:
                add_resolved((name, attr), {
                    "symbol": "%s.%s" % (name, attr) if attr else name,
                    "module": mod, "kind": "Import",
                    "signature": "from %s import %s" % (mod, orig) if orig else "import %s" % mod,
                    "file": relpath, "line": 0, "docstring": ""})
            return
        if not attr and name in definitions:
            d = definitions[name]
            add_resolved((name, ""), {
                "symbol": name, "kind": d["kind"], "signature": name,
                "file": d["file"], "line": d["line"], "docstring": ""})
            return
        if not attr and hasattr(builtins, name):
            obj = getattr(builtins, name)
            doc = (getattr(obj, "__doc__", "") or "").strip()
            add_resolved((name, ""), {
                "symbol": name, "kind": "builtin", "signature": name,
                "file": "builtins", "line": 0,
                "docstring": doc[:300]})

    calls = []
    for node in ast.walk(expr):
        if isinstance(node, ast.Call):
            callee = _dotted(node.func)
            if callee:
                calls.append(callee)
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name):
                resolve_name(node.value.func.id, node.attr)
            elif isinstance(node.value, ast.Name):
                resolve_name(node.value.id, node.attr)
            else:
                chain = _dotted(node)
                parts = chain.split(".")
                if len(parts) >= 2:
                    resolve_name(parts[0], ".".join(parts[1:]))
        elif isinstance(node, ast.Name):
            resolve_name(node.id)

    if isinstance(expr, ast.Name) and not occurrences and not resolved:
        return None

    primary_doc = next((r["docstring"] for r in resolved if r.get("docstring")), "")
    first_line = (occurrences[0]["line"] if occurrences
                  else (resolved[0]["line"] if resolved else 0))
    return {
        "name": raw,
        "kind": "Decorator" if is_decorator else type(expr).__name__,
        "signature": unparsed,
        "line": first_line,
        "span": 1,
        "decorators": [],
        "docstring": primary_doc,
        "statements": [],
        "occurrences": occurrences[:20],
        "resolved": resolved[:12],
        "calls": sorted(set(calls))[:20],
        "callees_defined_in_repo": [],
        "callers": [],
        "callers_truncated": False,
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
        if found is not None:
            facts["symbol"] = symbol_facts(found, path, root, tree, scan)
        else:
            expr_facts = _explain_expression(tree, path, root, scan, symbol)
            if expr_facts is None:
                facts.update({"status": "na", "reason": "no_symbol",
                              "detail": "no definition or expression %r in %s"
                                        % (symbol, facts["file"])})
                return facts
            facts["symbol"] = expr_facts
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


# --- docs -------------------------------------------------------------------

DOC_EXTS = {".md", ".rst", ".txt"}
MAX_DOC_FILES = 300


def _score_doc(text, symbol, terms, phrase):
    hay = (symbol + "\n" + text).lower()
    matched = sum(1 for t in terms if t in hay)
    if not matched:
        return 0
    if len(terms) <= 3 and matched < len(terms):
        return 0
    if len(terms) > 3 and matched < (len(terms) + 1) // 2:
        return 0
    score = matched * 3
    if phrase in hay:
        score += 10
    if symbol and any(t in symbol.lower() for t in terms):
        score += 4
    return score


def _doc_excerpt(text, terms, phrase, base_line):
    lines = text.splitlines()
    hit_idx = 0
    for idx, line in enumerate(lines):
        low = line.lower()
        if phrase in low or any(t in low for t in terms):
            hit_idx = idx
            break
    snippet = " ".join(ln.strip() for ln in lines[hit_idx:hit_idx + 3] if ln.strip())
    return base_line + hit_idx, snippet[:240]


def _scan_py_docs(path, label, source_tag, terms, phrase):
    try:
        tree = ast.parse(read_source(path))
    except (OSError, SyntaxError, ValueError):
        return []
    hits = []
    entries = [("module", tree)] + list(_named_definitions(tree))
    for qualname, node in entries:
        doc = ast.get_docstring(node, clean=True)
        if not doc:
            continue
        score = _score_doc(doc, qualname, terms, phrase)
        if not score:
            continue
        body = getattr(node, "body", [])
        doc_line = body[0].lineno if body else getattr(node, "lineno", 1)
        line, excerpt = _doc_excerpt(doc, terms, phrase, doc_line)
        hits.append({"file": label, "line": line,
                     "citation": "%s:%d" % (label, line),
                     "symbol": qualname, "kind": "docstring",
                     "source": source_tag, "excerpt": excerpt, "score": score})
    return hits


def _scan_text_docs(path, label, source_tag, terms, phrase):
    text = read_text(path)
    if not text:
        return []
    hits, heading = [], os.path.basename(label)
    lines = text.splitlines()
    for idx, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith("#"):
            heading = stripped.lstrip("#").strip() or heading
        score = _score_doc(stripped, heading, terms, phrase)
        if not score:
            continue
        snippet = " ".join(ln.strip() for ln in lines[idx - 1:idx + 2] if ln.strip())
        hits.append({"file": label, "line": idx,
                     "citation": "%s:%d" % (label, idx),
                     "symbol": heading, "kind": "doc",
                     "source": source_tag, "excerpt": snippet[:240],
                     "score": score})
        if len(hits) >= 5:
            break
    return hits


def _package_doc_files(package):
    try:
        spec = importlib.util.find_spec(package)
    except (ImportError, ValueError, ModuleNotFoundError, AttributeError):
        return None
    if spec is None:
        return None
    files = []
    if spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            if os.path.isdir(loc):
                files.extend(walk_files(loc, limit=MAX_DOC_FILES))
    elif spec.origin and os.path.isfile(spec.origin):
        files.append(spec.origin)
    return [f for f in files[:MAX_DOC_FILES]
            if f.endswith(".py") or os.path.splitext(f)[1].lower() in DOC_EXTS]


def docs(root, query, target="", package="", max_results=15):
    """Search local docs/docstrings and/or an installed Python package with
    exact ``file:line`` citations."""
    root = os.path.abspath(root)
    if not isinstance(query, str) or not query.strip():
        return {"status": "na", "reason": "empty_query",
                "detail": "query must be a non-empty string"}
    phrase = query.strip().lower()
    terms = sorted(set(re.findall(r"[a-z0-9_.-]+", phrase)))
    if not terms:
        return {"status": "na", "reason": "empty_query",
                "detail": "query has no searchable terms"}
    max_results = bounded(max_results, 1, 50, "max_results")

    sources = []
    if package:
        pkg_files = _package_doc_files(package.strip())
        if pkg_files is None:
            return {"status": "na", "reason": "no_package",
                    "detail": "package %r is not installed in %s"
                              % (package, sys.executable)}
        sources.append(("package:" + package.strip(), pkg_files, False))
    if target or not package:
        path = resolve_target(root, target) if target else root
        if path is None:
            return {"status": "na", "reason": "no_target",
                    "detail": "no file or directory at %r under %s"
                              % (target, root)}
        local_files = ([path] if os.path.isfile(path)
                       else walk_files(path, limit=MAX_DOC_FILES))
        local_files = [f for f in local_files
                       if (f.endswith(".py")
                           or os.path.splitext(f)[1].lower() in DOC_EXTS)
                       and _size(f) <= MAX_FILE_BYTES]
        sources.append(("local", local_files, True))

    hits, files_scanned = [], 0
    for source_tag, file_list, use_rel in sources:
        for one in file_list:
            files_scanned += 1
            label = rel(one, root) if use_rel else one
            if one.endswith(".py"):
                hits.extend(_scan_py_docs(one, label, source_tag, terms, phrase))
            else:
                hits.extend(_scan_text_docs(one, label, source_tag, terms, phrase))
    hits.sort(key=lambda h: (-h["score"], h["file"], h["line"]))
    truncated = len(hits) > max_results
    shown = hits[:max_results]
    return {"status": "done", "query": query.strip(), "target": target,
            "package": package.strip() if package else "",
            "hits": shown, "total_hits": len(hits),
            "files_scanned": files_scanned, "truncated": truncated}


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


_REVIEW_HINTS = {
    "F401": "Remove the unused import or use it.",
    "F821": "Define or import this name before referencing it.",
    "F841": "Use the assigned variable or remove it.",
    "E722": "Catch a specific exception type instead of bare except.",
    "B006": "Default to None and allocate the mutable object inside the function.",
    "S307": "Avoid eval(); use ast.literal_eval() for safe literal parsing.",
    "S102": "Avoid exec() on dynamic input.",
    "S602": "Avoid shell=True; pass an argument list instead.",
    "mutable-default": "Default to None and initialize the mutable value in the body.",
    "dynamic-code": "Avoid eval/exec/compile; use ast.literal_eval() for data.",
    "bare-except": "Catch a specific exception (e.g. except ValueError:) instead of bare except.",
    "long-function": "Split into smaller focused helper functions.",
    "deep-nesting": "Use early returns or extract helpers to flatten nesting.",
}


def _ast_bug_checks(path):
    """Generalized Python AST bug checks complementing ruff/structure."""
    try:
        tree = ast.parse(read_source(path))
    except (OSError, SyntaxError, ValueError):
        return []
    fname = os.path.basename(path)
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            callee = _dotted(node.func)
            if callee in ("eval", "exec", "compile"):
                out.append({"engine": "structure", "file": fname,
                            "line": node.lineno, "code": "dynamic-code",
                            "message": "calls %s() (dynamic code execution)" % callee})
        elif isinstance(node, ast.ExceptHandler) and node.type is None:
            out.append({"engine": "structure", "file": fname,
                        "line": node.lineno, "code": "bare-except",
                        "message": "bare except catches BaseException"})
    return out


def _enrich_review(got, path, mode):
    """Add exact file:line citations, fix hints, and generalized AST checks."""
    if not isinstance(got, dict) or got.get("status") != "done":
        return got
    findings = list(got.get("findings") or [])
    if mode == "lint" and path and os.path.isfile(path) and path.endswith(".py"):
        existing = {(f.get("line"), f.get("code")) for f in findings}
        for item in _ast_bug_checks(path):
            if (item["line"], item["code"]) not in existing:
                findings.append(item)
    ruff_lines = {(f.get("file"), f.get("line")) for f in findings
                  if (f.get("engine") or "").startswith("ruff")}
    deduped = []
    for f in findings:
        if f.get("engine") == "pyflakes" and (f.get("file"), f.get("line")) in ruff_lines:
            continue
        row = dict(f)
        fname = row.get("file") or ""
        line = row.get("line") or 0
        row["citation"] = ("%s:%d" % (fname, line)) if (fname and line) else fname
        hint = _REVIEW_HINTS.get(row.get("code") or "")
        if hint:
            row["hint"] = hint
        deduped.append(row)
    got["findings"] = deduped
    delta = len(deduped) - len(findings)
    if got.get("files") is None:
        counts = {}
        for f in deduped:
            eng = f.get("engine") or "unknown"
            counts[eng] = counts.get(eng, 0) + 1
        got["counts"] = counts
        got["total_findings"] = len(deduped)
    elif delta:
        got["total_findings"] = max(len(deduped), (got.get("total_findings") or 0) + delta)
    if deduped:
        got["clean"] = False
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
    return _enrich_review(_review_honesty(got, files), path, mode)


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
