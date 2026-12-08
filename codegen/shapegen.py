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
import textwrap
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "model"))

DEFAULT_APP = "/home/eclipse/Documents/GitHub/ego-backdoor"
MAX_SPAN = 96
STR_SENTINEL = "\x00str"
NUM_SENTINEL = 1 << 62
SKIP_DIRS = {".git", "__pycache__", "node_modules", "venv", ".venv", "build",
             "dist", ".mypy_cache", ".pytest_cache", "site-packages"}
ROUTE_RE = re.compile(r"\b(GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\s+(/\S*)")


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

    def summary(self):
        return {"path": self.path, "qualname": self.qualname,
                "kind": self.kind, "route": self.route,
                "statements": len(self.nodes), "bytes": len(self.source)}


def _line_offsets(lines):
    offs, pos = [], 0
    for line in lines:
        offs.append(pos)
        pos += len(line) + 1
    return offs


def _py_files(root):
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


def _shape(node, path, lines, offsets, in_class):
    first = min([d.lineno for d in node.decorator_list] + [node.lineno])
    start, end = first - 1, node.end_lineno
    source = "\n".join(lines[start:end])
    verb, route = _route_of(node)
    body = [s for s in node.body
            if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)
                    and isinstance(s.value.value, str))]
    kind = "route" if verb else ("method" if in_class else "function")
    qual = ("%s.%s" % (path, node.name)) if not in_class else \
           ("%s.%s.%s" % (path, "class", node.name))
    shape = Shape(path=path, qualname=qual, name=node.name, kind=kind,
                  source=source, route=("%s %s" % (verb, route)) if verb else "",
                  docstring=ast.get_docstring(node, clean=False) or "",
                  first_line=start,
                  nodes=body, lines=lines[start:end],
                  offsets=_line_offsets(lines[start:end]))
    return shape


def _collect(node, path, lines, offsets, out, in_class=False):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.ClassDef):
            _collect(child, path, lines, offsets, out, True)
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            shape = _shape(child, path, lines, offsets, in_class)
            out.append(shape)
            _collect(child, path, lines, offsets, out, in_class)
        else:
            _collect(child, path, lines, offsets, out, in_class)


def discover(roots, max_file_bytes=400_000):
    """Every function definition under ``roots``, as shapes.

    Files that do not parse are skipped rather than fatal: a corpus is full
    of files this branch has no business generating for. Returns
    ``(shapes, skipped)`` with ``skipped`` counting the unreadable files.
    """
    shapes, skipped = [], 0
    for root in roots:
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
            _collect(tree, os.path.relpath(path, root), lines,
                     _line_offsets(lines), shapes)
    return shapes, skipped


def _bound_names(node):
    names = set()
    args = list(node.args.posonlyargs) + list(node.args.args) + \
        list(node.args.kwonlyargs)
    for arg in args:
        names.add(arg.arg)
    if node.args.vararg:
        names.add(node.args.vararg.arg)
    if node.args.kwarg:
        names.add(node.args.kwarg.arg)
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


def slots_for(shape, max_span=MAX_SPAN, limit=None):
    """Structure slots, derived from the shape's own body statements.

    A statement is eligible when it is one line, within ``max_span`` bytes,
    and carries a literal or a name. Multi-line statements are skipped on
    purpose: a generation that stops at the first newline could not
    reproduce them, and a slot the fill cannot reach is a broken probe, not
    a measurement.
    """
    bound = _bound_names(ast.parse(textwrap.dedent(shape.source)).body[-1])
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
        new_tree = ast.parse(textwrap.dedent(assembled))
    except SyntaxError as exc:
        result["error"] = str(exc)[:120]
        return result
    result["parse"] = True
    try:
        old_tree = ast.parse(textwrap.dedent(original))
    except SyntaxError:
        return result
    result["literal"] = ast.dump(old_tree) == ast.dump(new_tree)
    blank_old = ast.dump(_Blank().visit(old_tree))
    blank_new = ast.dump(_Blank().visit(new_tree))
    result["structure"] = blank_old == blank_new
    result["exact"] = original.strip() == assembled.strip()
    return result


def coverage(shapes, kinds, min_statements=1, max_statements=12, limit=None):
    """What a tree offers, without a model: shapes, slots, ticket round trips."""
    keep = [s for s in shapes
            if s.kind in kinds and min_statements <= len(s.nodes) <= max_statements]
    if limit:
        keep = keep[:limit]
    rows, stats = [], {"shapes": 0, "slots": 0, "route": 0, "method": 0,
                       "function": 0, "name_match": 0, "name_checked": 0,
                       "docstring": 0}
    for shape in keep:
        slots = slots_for(shape)
        ticket = ticket_for(shape)
        stats["shapes"] += 1
        stats[shape.kind] = stats.get(shape.kind, 0) + 1
        stats["slots"] += len(slots)
        if shape.docstring:
            stats["docstring"] += 1
        if shape.route:
            stats["name_checked"] += 1
            if parse_ticket(ticket)["name"] == shape.name:
                stats["name_match"] += 1
        rows.append({"shape": shape.summary(), "ticket": ticket,
                     "slots": [{"text": s.text, "maxlen": s.maxlen}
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
                       "literal": 0, "exact": 0, "unchanged": 0, "empty": 0}
    for shape in shapes:
        slots = slots_for(shape)
        if not slots:
            continue
        fills, detail = [], []
        for slot in slots:
            # The slot starts after its indentation, so the prompt already
            # carries it and the fill must not repeat it.
            prompt = condition(shape, slot, fills)
            got = slot_editor.gen_span(model, gate, emb, idx,
                                       prompt.encode("utf-8"),
                                       stop=b"\n", maxlen=slot.maxlen,
                                       gforce=slot.gforce)
            repl = got.decode("utf-8", "replace").rstrip("\n").strip()
            fills.append((slot, repl))
            detail.append({"slot": slot.text, "gen": repl,
                           "same": repl == slot.text})
        assembled = assemble(shape, fills)
        graded = grade(shape.source, assembled)
        stats["shapes"] += 1
        stats["slots"] += len(slots)
        stats["unchanged"] += sum(1 for d in detail if d["same"])
        # A fill that stopped immediately leaves an empty statement: that is
        # a distinct outcome from a wrong one, and it is what makes the
        # assembled definition unparsable in most of the failures below.
        stats["empty"] += sum(1 for d in detail if not d["gen"])
        for key in ("parse", "structure", "literal", "exact"):
            stats[key] += 1 if graded[key] else 0
        rows.append({"shape": shape.summary(), "gates": graded,
                     "slots": detail, "source": shape.source,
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
    shapes, skipped = discover(roots)
    eligible = [s for s in shapes
                if s.kind in kinds
                and 1 <= len(s.nodes) <= args.max_statements][:args.limit]
    print(json.dumps({"stage": "discover", "roots": roots,
                      "shapes": len(shapes), "eligible": len(eligible),
                      "skipped_files": skipped}), flush=True)

    if not args.model:
        rows, stats = coverage(shapes, kinds, max_statements=args.max_statements,
                               limit=args.limit)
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
