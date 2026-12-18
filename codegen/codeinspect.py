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
import os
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


def _callers(root, name, scope, limit=20):
    """Where ``name`` is called under ``scope``, with the enclosing function.

    AST, not text: a comment or a string naming it is not a caller. Bounded by
    ``limit`` files scanned and ``limit`` hits reported.
    """
    hits = []
    for path in py_files(scope, limit=limit * 25):
        try:
            tree = ast.parse(read_source(path))
        except (OSError, SyntaxError, ValueError):
            continue
        owners = _enclosing(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _dotted(node.func).split(".")[-1] == name:
                hits.append({"file": rel(path, root), "line": node.lineno,
                             "in": owners.get(node, "")})
                if len(hits) >= limit:
                    return hits
    return hits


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
        "callers": _callers(root, short, scope),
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
                "detail": "%s is a directory; explain takes one file "
                          "(code_outline maps a tree)" % rel(path, root)}
    try:
        text = read_source(path)
        tree = ast.parse(text)
    except (OSError, SyntaxError, ValueError) as exc:
        return {"status": "na", "reason": "unreadable",
                "detail": "%s: %s" % (rel(path, root), exc)}
    facts = module_facts(path, root, tree=tree, text=text)
    scan = os.path.abspath(scope) if scope else os.path.dirname(path)
    if not os.path.isdir(scan):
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
    search = [path if os.path.isdir(path) else os.path.dirname(path)]
    shapes, skipped = shapegen.discover(search)
    if not os.path.isdir(path):
        shapes = [s for s in shapes if s.path and
                  os.path.basename(s.path) == os.path.basename(path)]
    eligible = [s for s in shapes
                if 1 <= len(s.nodes) <= 12][:max(1, int(limit))]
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


def review(root, target, mode="lint"):
    """The base's review handler over a disk target or a whole tree."""
    root = os.path.abspath(root)
    path = resolve_target(root, target) if target else None
    if path is None:
        return {"status": "na", "reason": "no_target",
                "detail": "no file or directory at %r under %s"
                          % (target, root)}
    security = mode == "security"
    if os.path.isdir(path):
        files = py_files(path)
        text = "review code" + (" for security" if security else "")
    else:
        files = []
        text = ("review %s for security" if security else "review %s") % path
    got = _base_rebar_code().review(files, text)
    if got is None:
        return {"status": "na", "reason": "not_a_review_command",
                "detail": text}
    return got


def outline(root, target):
    """The base's outline handler: structure as the parser sees it."""
    root = os.path.abspath(root)
    path = resolve_target(root, target) if target else None
    if path is None:
        return {"status": "na", "reason": "no_target",
                "detail": "no file or directory at %r under %s"
                          % (target, root)}
    if os.path.isdir(path):
        return {"status": "na", "reason": "not_a_file",
                "detail": "%s is a directory; outline takes one file"
                          % rel(path, root)}
    got = _base_rebar_code().outline([path], "outline %s" % path)
    if got is None:
        return {"status": "na", "reason": "not_an_outline_command",
                "detail": path}
    return got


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
