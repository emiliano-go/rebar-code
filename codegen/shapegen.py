"""General shape substitution: discover shapes, derive slots, grade results.

``slot_editor.py`` proved one thing on four hand-picked probes: with the
intent fixed deterministically, the byte model fills a short structure slot
with a substitute that parses and stays grounded. Everything around that
result was manual - four probes, one app file, one template line range and
one slot list per probe.

This module removes the per-probe knowledge. It reads any Python tree, finds
the substitutions a shape contains, writes the ticket for them, fills the
structure with the same generation path the baseline uses, and grades the
outcome structurally instead of by string equality.

A *shape* is a function definition with its decorator block, signature,
docstring and body statements, sliced out of a real file. Its *slots* are
derived:

  structure  one slot per single-line body statement that carries a literal
             or a name the shape binds, at most 96 bytes. The bound is the
             model's reach: the anchor around the span has to fit next to it
             inside roughly 128 bytes of conditioning.
  intent     the route, the function name and the docstring, filled
             deterministically from the ticket, because the branch measured
             that the model cannot write intent-bearing content.

*Tickets* are synthesized from the shape itself, so no hand-written intent is
needed per probe::

  # TODO: add GET /api/files - API endpoint for file listing.

Grading is a ladder, not one bit, because "it parses" and "it is the shape"
are different claims:

  parse      the assembled definition parses as Python
  structure  the AST equals the original with every string and number
             blanked: statement order, calls, attributes, names all match
  literal    the AST equals the original with literal values compared too
  exact      the assembled text equals the original text
  unchanged  the fill was byte-equal to the span it replaced, i.e. the model
             put back what it was handed rather than substituting

A generation that adds a statement, drops an argument or changes an operator
fails at ``structure``, which is the general form of "it cannot compose".

Coverage mode (the default) needs no checkpoint and no GPU: it reports what
the tree offers, which is what a larger codebase has to be checked for first.
``--model`` runs the fills.

    python3 codegen/shapegen.py --root /path/to/app            # coverage
    python3 codegen/shapegen.py --root /path/to/app --model    # fills
"""
import argparse
import ast
import json
import os
import re
import sys
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "model"))

from codegen_paths import APP as DEFAULT_APP
MAX_SPAN = 96
# The complex path is a probe bound, not a model claim: the measured reach is
# ~128-192 bytes of conditioning, so a span longer than this is reported as
# coverage and refused a fill rather than pretended reachable.
MAX_SPAN_COMPLEX = 160
STR_SENTINEL = "\x00str"
NUM_SENTINEL = 1 << 62
SKIP_DIRS = {".git", "__pycache__", "node_modules", "venv", ".venv", "build",
             "dist", ".mypy_cache", ".pytest_cache", "site-packages"}
ROUTE_RE = re.compile(r"\b(GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\s+(/\S*)")
RUNG_ORDER = ("parse", "structure", "literal", "exact")


@dataclass
class Slot:
    """One span of a shape that gets replaced, in source character offsets."""

    kind: str          # "structure" or "intent"
    start: int
    end: int
    text: str
    maxlen: int
    gforce: float
    node: object = field(default=None, repr=False)
    scope: str = "body"        # body | nested | signature | class
    stop: bytes = b"\n"        # byte that ends a generated fill


@dataclass
class Shape:
    path: str
    qualname: str
    name: str
    kind: str                    # route | method | function
    source: str                  # exact lines of the definition, decorators included
    route: str                   # "GET /api/files", "" when not a route
    docstring: str
    first_line: int = 0          # 0-based line of the shape's first line
    nodes: list = field(default_factory=list, repr=False)
    lines: list = field(default_factory=list, repr=False)
    offsets: list = field(default_factory=list, repr=False)
    async_: bool = False
    class_name: str = ""
    decorators: list = field(default_factory=list)
    returns: str = ""
    depth: int = 0
    node: object = field(default=None, repr=False)

    def summary(self):
        return {"path": self.path, "qualname": self.qualname,
                "kind": self.kind, "route": self.route,
                "statements": len(self.nodes), "bytes": len(self.source),
                "async": self.async_, "depth": self.depth}


def _line_offsets(lines):
    offs, pos = [], 0
    for line in lines:
        offs.append(pos)
        pos += len(line) + 1
    return offs


def _dedent_source(source):
    """Remove the definition's own indentation without trusting its docstring.

    ``textwrap.dedent`` computes the common prefix over every line, and a
    method whose docstring has unindented lines (``os.spawnv`` and 24 other
    stdlib definitions) has none, so the ``def`` line stays indented and the
    parse fails. The definition's first line is the authority here: strip
    exactly its indentation, and leave a line alone when it does not carry
    that much whitespace (a docstring's interior is inside a string and must
    not be rewritten).
    """
    lines = source.splitlines()
    if not lines:
        return source
    pad = len(lines[0]) - len(lines[0].lstrip())
    if not pad:
        return source
    out = []
    for line in lines:
        lead = len(line) - len(line.lstrip())
        out.append(line[pad:] if lead >= pad else line)
    return "\n".join(out)


def _py_files(root):
    """The Python files under ``root``; a file root is itself when it is one.

    Callers hand over a repository, a subtree, or the one file a target
    resolved to, so the walk has to accept all three instead of silently
    finding nothing for a file.
    """
    if os.path.isfile(root):
        if root.endswith(".py"):
            yield root
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            if name.endswith(".py"):
                yield os.path.join(dirpath, name)


def _route_of(node):
    """(verb, path) from the decorator closest to the definition, or ("", "")."""
    for dec in reversed(node.decorator_list):
        func = getattr(dec, "func", dec)
        verb = getattr(func, "attr", None) or getattr(func, "id", None)
        if not verb:
            continue
        for arg in getattr(dec, "args", []):
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) \
                    and arg.value.startswith("/"):
                return verb.upper(), arg.value
    return "", ""


def _shape(node, path, lines, offsets, scope, in_class):
    first = min([d.lineno for d in node.decorator_list] + [node.lineno])
    start, end = first - 1, node.end_lineno
    source = "\n".join(lines[start:end])
    verb, route = _route_of(node)
    body = [s for s in node.body
            if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)
                    and isinstance(s.value.value, str))]
    is_class = isinstance(node, ast.ClassDef)
    kind = "class" if is_class else (
        "route" if verb else ("method" if in_class else "function"))
    # The scope is the real nesting path, so a method of a class and a
    # function nested inside that method are different shapes with different
    # names instead of both being "class.<name>".
    qual = ".".join((path,) + scope + (node.name,))
    shape = Shape(path=path, qualname=qual, name=node.name, kind=kind,
                  source=source, route=("%s %s" % (verb, route)) if verb else "",
                  docstring=ast.get_docstring(node, clean=False) or "",
                  first_line=start,
                  nodes=body, lines=lines[start:end],
                  offsets=_line_offsets(lines[start:end]),
                  async_=isinstance(node, ast.AsyncFunctionDef),
                  class_name=(scope[-1] if in_class and scope else ""),
                  decorators=[ast.unparse(d) for d in node.decorator_list],
                  returns=ast.unparse(node.returns) if getattr(
                      node, "returns", None) is not None else "",
                  depth=len(scope), node=node)
    return shape


def _collect(node, path, lines, offsets, out, scope=(), in_class=False,
             include_classes=False):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.ClassDef):
            if include_classes:
                out.append(_shape(child, path, lines, offsets, scope, True))
            _collect(child, path, lines, offsets, out, scope + (child.name,),
                     True, include_classes)
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            shape = _shape(child, path, lines, offsets, scope, in_class)
            out.append(shape)
            _collect(child, path, lines, offsets, out, scope + (child.name,),
                     False, include_classes)
        else:
            _collect(child, path, lines, offsets, out, scope, in_class,
                     include_classes)


def discover(roots, max_file_bytes=400_000, include_classes=False):
    """Every function definition under ``roots``, as shapes.

    Files that do not parse are skipped rather than fatal: a corpus is full
    of files this branch has no business generating for. Returns
    ``(shapes, skipped)`` with ``skipped`` counting the unreadable files.
    ``include_classes`` adds the class definitions themselves (opt in: the
    recorded baseline is functions only, and a class body's slots are a
    different claim from a function's).
    """
    shapes, skipped = [], 0
    for root in roots:
        # A root may be one file (a tool target that resolved to it), so the
        # path a shape records is relative to the directory that holds it.
        rel_root = root if os.path.isdir(root) else os.path.dirname(root)
        for path in _py_files(root):
            try:
                if os.path.getsize(path) > max_file_bytes:
                    skipped += 1
                    continue
                with open(path, encoding="utf-8", errors="replace") as fh:
                    text = fh.read()
                tree = ast.parse(text)
            except (OSError, SyntaxError, ValueError):
                skipped += 1
                continue
            lines = text.splitlines()
            _collect(tree, os.path.relpath(path, rel_root), lines,
                     _line_offsets(lines), shapes,
                     include_classes=include_classes)
    return shapes, skipped


def _bound_names(node):
    names = set()
    args = getattr(node, "args", None)
    if args is not None:
        for arg in list(args.posonlyargs) + list(args.args) + \
                list(args.kwonlyargs):
            names.add(arg.arg)
        if args.vararg:
            names.add(args.vararg.arg)
        if args.kwarg:
            names.add(args.kwarg.arg)
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            names.add(sub.id)
        elif isinstance(sub, (ast.Import, ast.ImportFrom)):
            for alias in sub.names:
                names.add((alias.asname or alias.name).split(".")[0])
    return names


def _has_payload(stmt):
    for sub in ast.walk(stmt):
        if isinstance(sub, ast.Constant) and isinstance(
                sub.value, (str, int, float)) and not isinstance(sub.value, bool):
            return True
        if isinstance(sub, ast.Name):
            return True
    return False


COMPOUND_STMTS = tuple(getattr(ast, name) for name in
                       ("If", "For", "AsyncFor", "While", "With", "AsyncWith",
                        "Try", "TryStar", "Match") if hasattr(ast, name))


def _span(shape, node, whole_line=False):
    """(start, end, text) of an AST node in ``shape.source`` coordinates.

    ``whole_line`` reproduces the recorded slot definition for single-line
    statements (the text from the statement's column to the end of its line);
    without it the span is the node's exact extent, which is what a
    multi-line statement and a signature expression need.
    """
    first = node.lineno - 1 - shape.first_line
    last = node.end_lineno - 1 - shape.first_line
    if not 0 <= first < len(shape.lines) or not 0 <= last < len(shape.lines):
        return None
    start = shape.offsets[first] + node.col_offset
    if whole_line and node.lineno == node.end_lineno:
        end = shape.offsets[first] + len(shape.lines[first])
    else:
        end = shape.offsets[last] + node.end_col_offset
    if end <= start or end > len(shape.source):
        return None
    return start, end, shape.source[start:end]


def _walk_statements(stmts, scope="body"):
    """Statements under a shape, without entering nested definitions.

    Compound statements are not yielded themselves - a slot for an ``if``
    would overlap every slot inside it - but their bodies, else clauses,
    handlers and match cases are walked, so a statement nested in control
    flow is fillable. Nested functions and classes are their own shapes and
    are skipped here.
    """
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            continue
        if isinstance(stmt, COMPOUND_STMTS):
            for field_name in ("body", "orelse", "finalbody"):
                yield from _walk_statements(getattr(stmt, field_name, []) or [],
                                            "nested")
            for handler in getattr(stmt, "handlers", []) or []:
                yield from _walk_statements(handler.body, "nested")
            for case in getattr(stmt, "cases", []) or []:
                yield from _walk_statements(case.body, "nested")
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) \
                and isinstance(stmt.value.value, str):
            continue                       # docstring, not a statement
        yield scope, stmt


def _signature_exprs(node):
    """Defaults and annotations of a function definition."""
    args = node.args
    for default in list(args.defaults) + [d for d in args.kw_defaults if d]:
        yield default
    every = list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)
    every += [a for a in (args.vararg, args.kwarg) if a]
    for arg in every:
        if arg.annotation is not None:
            yield arg.annotation
    if node.returns is not None:
        yield node.returns


def _slots_complex(shape, max_span, limit):
    """Multi-line, nested, signature and class-body slots, in source order."""
    root = shape.node
    if root is None:
        try:
            root = ast.parse(_dedent_source(shape.source)).body[-1]
        except (SyntaxError, IndexError):
            return []
    bound = _bound_names(root)
    candidates = []
    if isinstance(root, (ast.FunctionDef, ast.AsyncFunctionDef)):
        candidates += [("signature", n) for n in _signature_exprs(root)]
    scope = "class" if isinstance(root, ast.ClassDef) else "body"
    candidates += list(_walk_statements(shape.nodes, scope))
    out = []
    for scope_name, node in candidates:
        span = _span(shape, node, whole_line=(scope_name != "signature"))
        if span is None:
            continue
        start, end, text = span
        if not text or len(text.encode("utf-8")) > max_span:
            continue
        if not _has_payload(node):
            continue
        # A body slot must be tied to the shape (a name it binds, or a string
        # literal); a signature expression is the declaration itself, so a
        # builtin annotation like ``int`` is a legitimate slot even though the
        # shape never binds it.
        if scope_name != "signature" and not any(
                isinstance(sub, ast.Name) and sub.id in bound
                for sub in ast.walk(node)) and not any(
                isinstance(sub, ast.Constant) and isinstance(sub.value, str)
                for sub in ast.walk(node)):
            continue
        if any(s.start == start for s in out):
            continue
        out.append(Slot(kind="structure", start=start, end=end, text=text,
                        maxlen=max_span, gforce=0.9, node=node,
                        scope=scope_name,
                        stop=b"," if scope_name == "signature" else b"\n"))
        if limit and len(out) >= limit:
            break
    out.sort(key=lambda slot: slot.start)
    return out


def slots_for(shape, max_span=None, limit=None, mode="lines"):
    """Structure slots, derived from the shape's own body statements.

    A statement is eligible when it is one line, within ``max_span`` bytes,
    and carries a literal or a name. Multi-line statements are skipped on
    purpose: a generation that stops at the first newline could not
    reproduce them, and a slot the fill cannot reach is a broken probe, not
    a measurement.

    ``mode="complex"`` is the opt-in extension, not a replacement: it keeps
    every single-line body slot and adds multi-line statements, statements
    nested inside control flow, signature defaults/annotations/return, and
    class-body statements. Each slot records its ``scope`` so a result can
    say which kind it came from, and a span over ``max_span`` is still
    refused (``MAX_SPAN_COMPLEX`` is a probe bound tied to the measured
    reach, not a claim that the model can fill it).
    """
    if max_span is None:
        max_span = MAX_SPAN if mode == "lines" else MAX_SPAN_COMPLEX
    if mode == "complex":
        return _slots_complex(shape, max_span, limit)
    root = shape.node
    if root is None:
        root = ast.parse(_dedent_source(shape.source)).body[-1]
    bound = _bound_names(root)
    out = []
    for node in shape.nodes:
        if node.lineno != node.end_lineno:
            continue
        rel = node.lineno - 1 - shape.first_line
        if not 0 <= rel < len(shape.lines):
            continue
        line = shape.lines[rel]
        text = line[node.col_offset:]
        if not text or len(text.encode("utf-8")) > max_span or not _has_payload(node):
            continue
        if not any(isinstance(sub, ast.Name) and sub.id in bound
                   for sub in ast.walk(node)) and not any(
                isinstance(sub, ast.Constant) and isinstance(sub.value, str)
                for sub in ast.walk(node)):
            continue
        out.append(Slot(kind="structure",
                        start=shape.offsets[rel] + node.col_offset,
                        end=shape.offsets[rel] + len(line), text=text,
                        maxlen=max_span, gforce=0.9, node=node))
        if limit and len(out) >= limit:
            break
    return out


def ticket_for(shape):
    """The intent line, synthesized from the shape rather than hand-written."""
    if shape.route:
        desc = _first_sentence(shape.docstring) or shape.route
        return "# TODO: add %s - %s" % (shape.route, desc)
    desc = _first_sentence(shape.docstring) or "no docstring"
    return "# TODO: add function %s - %s" % (shape.name, desc)


def _first_sentence(text):
    text = " ".join(text.split())
    if not text:
        return ""
    end = text.find(". ")
    return text if end < 0 else text[:end + 1]


def parse_ticket(line):
    """Ticket text -> the intent it states. Round trip by construction."""
    body = line.split("# TODO:", 1)[-1].strip()
    match = ROUTE_RE.search(body)
    verb, route = (match.group(1), match.group(2)) if match else ("", "")
    desc = body.split(" - ", 1)[1].strip() if " - " in body else body
    if route:
        stem = route.rstrip("/").rsplit("/", 1)[-1].replace("-", "_")
        name = "%s_%s" % (verb.lower(), stem) if stem else verb.lower()
    else:
        name = body.replace("add function ", "").split(" - ")[0].strip()
    return {"verb": verb, "route": route, "name": name, "doc": desc}


def fill_ticket(line, kind, shape_name=""):
    """Deterministic fill for an intent slot."""
    ticket = parse_ticket(line)
    if kind == "route":
        return ticket["route"]
    if kind == "name":
        return ticket["name"] or shape_name
    if kind == "doc":
        doc = ticket["doc"]
        return doc[0].upper() + doc[1:].rstrip(".") + "." if doc else "API endpoint."
    return ""


def assemble(shape, fills):
    """Apply ``(slot, replacement)`` pairs, ordered, offsets tracked."""
    src, delta = shape.source, 0
    for slot, text in sorted(fills, key=lambda pair: pair[0].start):
        start = slot.start + delta
        end = slot.end + delta
        src = src[:start] + text + src[end:]
        delta += len(text) - (slot.end - slot.start)
    return src


def prefix_of(shape, fills, slot):
    """The text in front of ``slot`` after the fills already applied.

    This is the anchor the model actually sees, which is the shape from its
    first decorator line up to the slot.
    """
    delta = sum(len(text) - (s.end - s.start) for s, text in fills)
    return assemble(shape, fills)[:slot.start + delta]


def condition(shape, slot, fills):
    """The ticket, then the anchor: the conditioning the fill is given.

    The ticket is first for two reasons. It states the intent the shape was
    synthesized for, which is how ``slot_editor`` builds its draft, and it
    keeps the conditioning longer than the retriever's k plus context
    window: a one-line definition leaves under 24 bytes of anchor and
    ``gen_span`` would slice a short pre-context and fail to score.
    """
    return ticket_for(shape) + "\n" + prefix_of(shape, fills, slot)


class _Blank(ast.NodeTransformer):
    def visit_Constant(self, node):
        value = node.value
        if isinstance(value, str):
            return ast.Constant(value=STR_SENTINEL)
        if isinstance(value, bool) or value is None:
            return node
        if isinstance(value, (int, float, complex)):
            return ast.Constant(value=NUM_SENTINEL)
        return node


def grade(original, assembled):
    """The ladder from the module docstring, as a dict of booleans."""
    result = {"parse": False, "structure": False, "literal": False,
              "exact": False}
    try:
        new_tree = ast.parse(_dedent_source(assembled))
    except SyntaxError as exc:
        result["error"] = str(exc)[:120]
        return result
    result["parse"] = True
    try:
        old_tree = ast.parse(_dedent_source(original))
    except SyntaxError:
        return result
    result["literal"] = ast.dump(old_tree) == ast.dump(new_tree)
    blank_old = ast.dump(_Blank().visit(old_tree))
    blank_new = ast.dump(_Blank().visit(new_tree))
    result["structure"] = blank_old == blank_new
    result["exact"] = original.strip() == assembled.strip()
    return result


def rung_score(graded):
    """How far up the ladder a grade got: 0 (no parse) to 4 (exact)."""
    return sum(1 for key in RUNG_ORDER if graded.get(key))


def _error_line(graded):
    match = re.search(r"line (\d+)", graded.get("error", "") or "")
    return int(match.group(1)) if match else None


def _repair_moves(shape, fills, graded):
    """Candidate revert sets, most likely cause first.

    A parse error names a line, so the slots overlapping it are tried as one
    move; an empty fill is the commonest single cause, so all empty fills are
    tried together before single reverts; the all-fills move is the floor and
    is accepted only because the original parses, which is why a repair that
    lands there is reported as unchanged, never as a hit.
    """
    moves = []
    err = _error_line(graded)
    if err is not None:
        line = err + shape.first_line
        hits = tuple(i for i, (slot, _text) in enumerate(fills)
                     if slot.node is not None
                     and slot.node.lineno <= line <= slot.node.end_lineno)
        if hits:
            moves.append(hits)
    empties = tuple(i for i, (_slot, text) in enumerate(fills) if not text)
    if empties:
        moves.append(empties)
    moves += [(i,) for i in range(len(fills) - 1, -1, -1)]
    if len(fills) > 1:
        moves.append(tuple(range(len(fills))))
    seen, out = set(), []
    for move in moves:
        if move and move not in seen:
            seen.add(move)
            out.append(move)
    return out


def repair(shape, fills, graded=None, budget=8):
    """Bounded, AST-checked repair of an assembled shape.

    A move reverts a set of fills to the text they replaced. Moves are tried
    in the order ``_repair_moves`` gives and a move is accepted only when it
    strictly improves the ladder, so repair can never lower a rung and can
    never turn a non-parsing assembly into a claimed hit: the best it can do
    with no real substitute is the original shape, which ``repaired_unchanged``
    labels. ``budget`` counts graded candidate assemblies.

    Returns ``(fills, graded, log)``.
    """
    graded = graded or grade(shape.source, assemble(shape, fills))
    log = {"tries": 0, "accepted": [], "improved": False, "refused": False,
           "repaired_unchanged": False, "budget_exhausted": False}
    if budget <= 0 or graded.get("structure") or not fills:
        log["refused"] = not graded.get("parse")
        return fills, graded, log
    current, current_g = list(fills), graded
    while log["tries"] < budget:
        moved = False
        for move in _repair_moves(shape, current, current_g):
            if log["tries"] >= budget:
                break
            cand = [(slot, slot.text if i in move else text)
                    for i, (slot, text) in enumerate(current)]
            cand_g = grade(shape.source, assemble(shape, cand))
            log["tries"] += 1
            if rung_score(cand_g) > rung_score(current_g):
                current, current_g = cand, cand_g
                log["accepted"].append(list(move))
                log["improved"] = True
                moved = True
                break
        if not moved or current_g.get("structure"):
            break
    log["budget_exhausted"] = log["tries"] >= budget and not current_g.get(
        "structure")
    log["refused"] = not current_g.get("parse")
    log["repaired_unchanged"] = bool(current_g.get("parse")) and all(
        text == slot.text for slot, text in current)
    return current, current_g, log


def fill_shape(shape, generator, slots=None, repair_budget=0, max_attempts=1,
               verify_steps=False, step_budget=None):
    """Fill slots one at a time, each step optionally gated by the AST.

    ``generator(shape, slot, fills, attempt) -> str | None`` supplies one
    candidate for one slot; ``attempt`` is the retry number for that slot.
    With ``verify_steps`` the assembly after every fill is parsed and a fill
    that breaks it is retried (bounded by ``max_attempts``) and then reverted
    rather than committed, so a later slot is never conditioned on broken
    code. ``step_budget`` caps total generator attempts.

    The final assembly is graded on the ladder and may be repaired with the
    bounded, AST-checked ``repair``. ``solved`` is true only when the result
    reaches ``structure`` *and* at least one fill actually changed something:
    a repair that puts the original back is unchanged, not a hit.

    Returns ``(fills, graded, log)``.
    """
    slots = slots if slots is not None else slots_for(shape)
    fills = []
    log = {"attempts": 0, "reverted": [], "steps": [], "budget_exhausted":
           False, "repair": None}
    for slot in slots:
        got = None
        for attempt in range(max_attempts):
            if step_budget is not None and log["attempts"] >= step_budget:
                log["budget_exhausted"] = True
                break
            cand = generator(shape, slot, fills, attempt)
            log["attempts"] += 1
            if cand is None:
                continue
            if verify_steps:
                trial = fills + [(slot, cand)]
                trial_g = grade(shape.source, assemble(shape, trial))
                # Parse alone accepts a deleted statement: an empty fill is
                # still valid Python, and the recorded model run leaves 5 of
                # 33 spans empty. A deletion is not a substitute, so the step
                # gate refuses it and the retry gets a chance instead.
                empty = not cand.strip() and bool(slot.text.strip())
                log["steps"].append({"slot": slot.start, "attempt": attempt,
                                     "parse": bool(trial_g.get("parse")),
                                     "empty": empty})
                if not trial_g.get("parse") or empty:
                    continue
            got = cand
            break
        if got is None:
            got = slot.text
            log["reverted"].append(slot.start)
        fills.append((slot, got))
    graded = grade(shape.source, assemble(shape, fills))
    if repair_budget:
        fills, graded, repair_log = repair(shape, fills, graded, repair_budget)
        log["repair"] = repair_log
    log["unchanged"] = sum(1 for slot, text in fills if text == slot.text)
    log["changed"] = len(fills) - log["unchanged"]
    log["solved"] = bool(graded.get("structure")) and log["changed"] > 0
    return fills, graded, log


def coverage(shapes, kinds, min_statements=1, max_statements=12, limit=None,
             slot_mode="lines", max_span=None):
    """What a tree offers, without a model: shapes, slots, ticket round trips."""
    keep = [s for s in shapes
            if s.kind in kinds and min_statements <= len(s.nodes)
            and (max_statements <= 0 or len(s.nodes) <= max_statements)]
    if limit:
        keep = keep[:limit]
    rows, stats = [], {"shapes": 0, "slots": 0, "route": 0, "method": 0,
                       "function": 0, "name_match": 0, "name_checked": 0,
                       "docstring": 0, "class": 0, "async": 0,
                       "shapes_with_slots": 0, "slots_multiline": 0,
                       "slots_nested": 0, "slots_signature": 0,
                       "slots_class": 0}
    for shape in keep:
        slots = slots_for(shape, max_span=max_span or (
            MAX_SPAN if slot_mode == "lines" else MAX_SPAN_COMPLEX),
            mode=slot_mode)
        ticket = ticket_for(shape)
        stats["shapes"] += 1
        stats[shape.kind] = stats.get(shape.kind, 0) + 1
        stats["slots"] += len(slots)
        stats["shapes_with_slots"] += 1 if slots else 0
        stats["async"] += 1 if shape.async_ else 0
        stats["slots_multiline"] += sum(1 for s in slots if "\n" in s.text)
        for scope in ("nested", "signature", "class"):
            stats["slots_" + scope] += sum(1 for s in slots if s.scope == scope)
        if shape.docstring:
            stats["docstring"] += 1
        if shape.route:
            stats["name_checked"] += 1
            if parse_ticket(ticket)["name"] == shape.name:
                stats["name_match"] += 1
        rows.append({"shape": shape.summary(), "ticket": ticket,
                     "slots": [{"text": s.text, "maxlen": s.maxlen,
                                "scope": s.scope}
                               for s in slots]})
    return rows, stats


def run_model(args, shapes):
    """Fill every structure slot with the branch's generation path.

    ``slot_editor`` is imported here, not at module level, so coverage mode
    stays free of torch and of the base checkout. Its ``gen_span`` is the
    measured path: V2 retrieval, gate-mixed probabilities, greedy byte loop.
    """
    import slot_editor
    from core import load_gate, load_model
    from obindex import ByteIndexV2, prefill_v2

    slot_editor.dev = args.dev
    model, _ = load_model(args.ckpt, dev=args.dev)
    emb = model.emb.weight.detach()
    gate = load_gate(model, args.gate_ckpt)
    idx = ByteIndexV2(table_bits=20, k=8, cands=16, ctx=16, device=args.dev)
    windows = prefill_v2(model, idx, args.index, batch=8, reverse=True)
    print(json.dumps({"stage": "prefill", "index": args.index,
                      "windows": windows}), flush=True)

    rows, stats = [], {"shapes": 0, "slots": 0, "parse": 0, "structure": 0,
                       "literal": 0, "exact": 0, "unchanged": 0, "empty": 0,
                       "solved": 0, "repaired": 0, "repair_tries": 0,
                       "reverted": 0, "refused": 0, "multiline": 0,
                       "signature": 0, "nested": 0}
    for shape in shapes:
        slots = slots_for(shape, max_span=args.max_span or (
            MAX_SPAN if args.slot_mode == "lines" else MAX_SPAN_COMPLEX),
            mode=args.slot_mode)
        if not slots:
            continue
        last_error = [""]

        def model_generator(_shape, slot, fills, attempt, _err=last_error):
            # The slot starts after its indentation, so the prompt already
            # carries it and the fill must not repeat it. A retry carries the
            # AST gate's verdict: the reasoning pass showed the failure is
            # chain length, so the retry gets the error, not more budget.
            prompt = condition(shape, slot, fills)
            if attempt and _err[0]:
                prompt += "\n# AST gate: previous fill did not parse: %s" % _err[0]
            got = slot_editor.gen_span(model, gate, emb, idx,
                                       prompt.encode("utf-8"),
                                       stop=slot.stop, maxlen=slot.maxlen,
                                       gforce=slot.gforce)
            repl = got.decode("utf-8", "replace").rstrip("\n").strip()
            trial = grade(shape.source, assemble(shape, fills + [(slot, repl)]))
            _err[0] = trial.get("error", "")
            return repl

        fills, graded, flog = fill_shape(
            shape, model_generator, slots=slots,
            repair_budget=args.repair_budget,
            max_attempts=args.max_attempts,
            verify_steps=args.verify_steps,
            step_budget=args.step_budget or None)
        assembled = assemble(shape, fills)
        detail = [{"slot": slot.text, "gen": text, "same": text == slot.text,
                   "scope": slot.scope} for slot, text in fills]
        stats["shapes"] += 1
        stats["slots"] += len(slots)
        stats["unchanged"] += sum(1 for d in detail if d["same"])
        stats["solved"] += 1 if flog["solved"] else 0
        stats["reverted"] += len(flog["reverted"])
        stats["multiline"] += sum(1 for s in slots if "\n" in s.text)
        stats["signature"] += sum(1 for s in slots if s.scope == "signature")
        stats["nested"] += sum(1 for s in slots if s.scope == "nested")
        if flog["repair"]:
            stats["repair_tries"] += flog["repair"]["tries"]
            stats["repaired"] += 1 if flog["repair"]["improved"] else 0
        stats["refused"] += 0 if graded["parse"] else 1
        # A fill that stopped immediately leaves an empty statement: that is
        # a distinct outcome from a wrong one, and it is what makes the
        # assembled definition unparsable in most of the failures below.
        stats["empty"] += sum(1 for d in detail if not d["gen"])
        for key in ("parse", "structure", "literal", "exact"):
            stats[key] += 1 if graded[key] else 0
        rows.append({"shape": shape.summary(), "gates": graded,
                     "fill_log": flog, "slots": detail, "source": shape.source,
                     "assembled": assembled})
        print(json.dumps({"shape": shape.qualname, "gates": graded}),
              flush=True)
    return rows, stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", action="append",
                    help="source tree to discover in; repeatable")
    ap.add_argument("--kinds", default="route,method,function")
    ap.add_argument("--limit", type=int, default=20,
                    help="how many shapes to keep")
    ap.add_argument("--max-statements", type=int, default=12)
    ap.add_argument("--slot-mode", choices=("lines", "complex"),
                    default="lines",
                    help="lines is the recorded baseline; complex adds "
                         "multi-line, nested, signature and class-body slots")
    ap.add_argument("--max-span", type=int, default=0,
                    help="override the slot span bound (0 = mode default)")
    ap.add_argument("--include-classes", action="store_true",
                    help="also treat class definitions as shapes")
    ap.add_argument("--repair-budget", type=int, default=0,
                    help="graded assemblies the AST-checked repair may try")
    ap.add_argument("--max-attempts", type=int, default=1,
                    help="fill attempts per slot, each gated when --verify-steps")
    ap.add_argument("--verify-steps", action="store_true",
                    help="parse after every fill and retry/revert a broken one")
    ap.add_argument("--step-budget", type=int, default=0,
                    help="cap on total fill attempts (0 = no cap)")
    ap.add_argument("--model", action="store_true",
                    help="run the fills (needs a checkpoint and a corpus)")
    ap.add_argument("--index", default="/data/ornith-byte/plain/fa-full")
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/codegen_fa_bal.pt")
    ap.add_argument("--gate-ckpt", default="/data/ornith-byte/rebar8_copygate.pt")
    ap.add_argument("--dev", default="cuda")
    ap.add_argument("--out", default="/data/ornith-byte/runs/shapegen.jsonl")
    args = ap.parse_args(argv)

    roots = args.root or [DEFAULT_APP]
    kinds = {k.strip() for k in args.kinds.split(",") if k.strip()}
    shapes, skipped = discover(roots, include_classes=args.include_classes)
    eligible = [s for s in shapes
                if s.kind in kinds
                and 1 <= len(s.nodes)
                and (args.max_statements <= 0
                     or len(s.nodes) <= args.max_statements)][:args.limit]
    print(json.dumps({"stage": "discover", "roots": roots,
                      "shapes": len(shapes), "eligible": len(eligible),
                      "skipped_files": skipped}), flush=True)

    if not args.model:
        rows, stats = coverage(shapes, kinds, max_statements=args.max_statements,
                               limit=args.limit, slot_mode=args.slot_mode,
                               max_span=args.max_span or None)
    else:
        rows, stats = run_model(args, eligible)
    stats = dict(stats, skipped_files=skipped, model=bool(args.model))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    print(json.dumps({"stage": "done", "out": args.out, "stats": stats}),
          flush=True)
    print("SHAPEGEN shapes=%d slots=%d mode=%s structure=%s literal=%s" % (
        stats["shapes"], stats["slots"],
        "model" if args.model else "coverage",
        "%d/%d" % (stats.get("structure", 0), stats["shapes"]) if args.model else "-",
        "%d/%d" % (stats.get("literal", 0), stats["shapes"]) if args.model else "-"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
