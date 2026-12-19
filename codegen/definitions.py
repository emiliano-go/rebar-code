"""Rich definition extraction for arbitrary Python source.

Pure ``ast`` + ``symtable``: nothing here imports, executes or evaluates the
code it reads. Every field is a fact taken from the tree (with line numbers)
or explicitly marked unavailable; nothing is guessed into a fact.

    parse(source, filename)          -> (tree, error)
    extract(tree, source, filename)  -> [Definition]   (flat, source order)
    resolve_calls(defs)              -> fills calls_internal / recursion
    describe_expr(node)              -> short generic text for any expression
    own_scope(node)                  -> one scope's statements, nested blocks

A ``Definition`` is a class or a function (module-level, method or nested);
``Definition.to_dict()`` is JSON-ready and ``.signature`` is the one-line
declaration. Anonymous ``lambda`` bodies are not definitions: they are
described inside the statement that contains them.
"""
import ast
import builtins
import dataclasses
import symtable
from dataclasses import dataclass, field

MAX_TEXT = 120
MAX_CONST = 30
MAX_PARAM_TEXT = 80

_BIN = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/",
        ast.FloorDiv: "//", ast.Mod: "%", ast.Pow: "**", ast.BitOr: "|",
        ast.BitAnd: "&", ast.BitXor: "^", ast.LShift: "<<", ast.RShift: ">>",
        ast.MatMult: "@"}
_CMP = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=",
        ast.Gt: ">", ast.GtE: ">=", ast.Is: "is", ast.IsNot: "is not",
        ast.In: "in", ast.NotIn: "not in"}
_COMP = {ast.ListComp: "list", ast.SetComp: "set", ast.DictComp: "dict",
         ast.GeneratorExp: "generator"}
_SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}
_TRY_TYPES = (ast.Try,) + ((ast.TryStar,) if hasattr(ast, "TryStar") else ())


def _short(text, limit=MAX_TEXT):
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _unparse(node):
    try:
        return ast.unparse(node)
    except Exception:  # unparse is best-effort, never fatal
        return type(node).__name__


def annotation_text(node):
    """The annotation exactly as written (unparsed), or None."""
    if node is None:
        return None
    return _short(_unparse(node), MAX_PARAM_TEXT)


# ---------------------------------------------------------------- expressions

def describe_expr(node, depth=0):
    """Short generic text for any expression node.

    Describes what the tree says (a call to X with 2 arguments, a list
    comprehension over Y), never what it means: no name is interpreted.
    Recursion is bounded, so an arbitrarily deep expression is safe.
    """
    if node is None:
        return "None"
    if depth > 5:
        return "<%s>" % type(node).__name__.lower()
    d = depth + 1
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str) and len(node.value) > 40:
            # long literals are not echoed: a report describes structure,
            # it does not dump file content.
            return "a string constant (%d chars)" % len(node.value)
        return _short(repr(node.value), MAX_CONST)
    if isinstance(node, ast.Attribute):
        return "%s.%s" % (describe_expr(node.value, d), node.attr)
    if isinstance(node, ast.Call):
        args = [describe_expr(a, d) for a in node.args[:3]]
        if len(node.args) > 3:
            args.append("...")
        args += ["**" + describe_expr(k.value, d) if k.arg is None
                 else "%s=%s" % (k.arg, describe_expr(k.value, d))
                 for k in node.keywords[:2]]
        return "%s(%s)" % (describe_expr(node.func, d), ", ".join(args))
    if isinstance(node, ast.Subscript):
        return "%s[%s]" % (describe_expr(node.value, d),
                           describe_expr(node.slice, d))
    if isinstance(node, ast.BinOp):
        return "%s %s %s" % (describe_expr(node.left, d),
                            _BIN.get(type(node.op), type(node.op).__name__),
                            describe_expr(node.right, d))
    if isinstance(node, ast.BoolOp):
        op = "and" if isinstance(node.op, ast.And) else "or"
        return (" %s " % op).join(describe_expr(v, d) for v in node.values[:3])
    if isinstance(node, ast.UnaryOp):
        op = {ast.Not: "not ", ast.USub: "-", ast.UAdd: "+",
              ast.Invert: "~"}.get(type(node.op), "")
        return op + describe_expr(node.operand, d)
    if isinstance(node, ast.Compare):
        parts = [describe_expr(node.left, d)]
        for op, comp in zip(node.ops, node.comparators):
            parts.append(_CMP.get(type(op), type(op).__name__))
            parts.append(describe_expr(comp, d))
        return " ".join(parts)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        kind = {ast.List: "list", ast.Tuple: "tuple", ast.Set: "set"}[
            type(node)]
        inner = ", ".join(describe_expr(e, d) for e in node.elts[:3])
        if len(node.elts) > 3:
            inner += ", ..."
        return "a %s of %d element(s)%s" % (
            kind, len(node.elts), (" [%s]" % inner) if inner else "")
    if isinstance(node, ast.Dict):
        keys = ["**" + describe_expr(v, d) if k is None
                else describe_expr(k, d)
                for k, v in list(zip(node.keys, node.values))[:3]]
        return "a dict with %d key(s)%s" % (
            len(node.keys), (" {%s}" % ", ".join(keys)) if keys else "")
    if isinstance(node, tuple(_COMP)):
        gens = node.generators
        first = gens[0] if gens else None
        over = describe_expr(first.iter, d) if first is not None else "?"
        filters = sum(len(g.ifs) for g in gens)
        return "a %s comprehension over %s%s" % (
            _COMP[type(node)], over,
            (" with %d filter(s)" % filters) if filters else "")
    if isinstance(node, ast.Lambda):
        return "a lambda with %d parameter(s)" % (
            len(node.args.posonlyargs) + len(node.args.args)
            + len(node.args.kwonlyargs)
            + (1 if node.args.vararg else 0)
            + (1 if node.args.kwarg else 0))
    if isinstance(node, ast.Await):
        return "await %s" % describe_expr(node.value, d)
    if isinstance(node, ast.Yield):
        return "yield %s" % describe_expr(node.value, d)
    if isinstance(node, ast.YieldFrom):
        return "yield from %s" % describe_expr(node.value, d)
    if isinstance(node, ast.IfExp):
        return "%s if %s else %s" % (describe_expr(node.body, d),
                                    describe_expr(node.test, d),
                                    describe_expr(node.orelse, d))
    if isinstance(node, ast.NamedExpr):
        return "%s := %s" % (describe_expr(node.target, d),
                             describe_expr(node.value, d))
    if isinstance(node, ast.JoinedStr):
        return "an f-string with %d part(s)" % len(node.values)
    if isinstance(node, ast.Starred):
        return "*%s" % describe_expr(node.value, d)
    if isinstance(node, ast.Slice):
        return "slice(%s)" % ", ".join(
            describe_expr(p, d) for p in (node.lower, node.upper, node.step)
            if p is not None)
    return "<%s>" % type(node).__name__.lower()


# ------------------------------------------------------------------- scopes

def own_scope(node):
    """Statements of one scope, nested blocks included.

    Returns ``[(node, depth, block_path)]`` in source order. ``depth`` is the
    block nesting (0 for a direct statement of the body) and ``block_path``
    names the enclosing blocks, e.g. ``("try", "except")``. Bodies of nested
    functions, classes and lambdas are *not* descended into: each definition
    is its own scope and gets its own record. ``ExceptHandler`` and
    ``match_case`` pseudo-statements are yielded with their depth so a reader
    sees where a handler body belongs.
    """
    out = []

    def block(stmts, depth, path):
        for s in stmts:
            out.append((s, depth, path))
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef,
                              ast.ClassDef)):
                continue
            if isinstance(s, ast.If):
                block(s.body, depth + 1, path + ("if",))
                block(s.orelse, depth + 1, path + ("else",))
            elif isinstance(s, (ast.For, ast.AsyncFor)):
                block(s.body, depth + 1, path + ("for",))
                block(s.orelse, depth + 1, path + ("for-else",))
            elif isinstance(s, ast.While):
                block(s.body, depth + 1, path + ("while",))
                block(s.orelse, depth + 1, path + ("while-else",))
            elif isinstance(s, (ast.With, ast.AsyncWith)):
                block(s.body, depth + 1, path + ("with",))
            elif isinstance(s, _TRY_TYPES):
                block(s.body, depth + 1, path + ("try",))
                for h in s.handlers:
                    out.append((h, depth + 1, path + ("try", "except")))
                    block(h.body, depth + 2, path + ("try", "except"))
                block(s.orelse, depth + 1, path + ("try", "else"))
                block(s.finalbody, depth + 1, path + ("try", "finally"))
            elif isinstance(s, ast.Match):
                for case in s.cases:
                    out.append((case, depth + 1, path + ("match",)))
                    block(case.body, depth + 2, path + ("match",))
            else:
                # A compound statement this module does not know yet (a new
                # AST node in a future Python): descend into its statement
                # children under its own node name rather than lose them.
                for child in ast.iter_child_nodes(s):
                    if isinstance(child, ast.stmt):
                        block([child], depth + 1,
                              path + (type(s).__name__.lower(),))

    block(getattr(node, "body", []), 0, ())
    return out


def _scope_nodes(node):
    """Every node inside one scope, nested scopes excluded."""
    for s, _, _ in own_scope(node):
        if isinstance(s, ast.ExceptHandler):
            yield s
            if s.type is not None:
                yield from _expr_nodes(s.type)
            continue
        if isinstance(s, ast.match_case):
            yield s
            yield from _expr_nodes(s.pattern)
            if s.guard is not None:
                yield from _expr_nodes(s.guard)
            continue
        yield s
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef,
                          ast.ClassDef)):
            continue
        for child in ast.iter_child_nodes(s):
            if isinstance(child, (ast.stmt, ast.ExceptHandler,
                                  ast.match_case)):
                continue
            yield from _expr_nodes(child)


def _expr_nodes(node):
    yield node
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                              ast.ClassDef, ast.Lambda)):
            continue
        yield from _expr_nodes(child)


# ------------------------------------------------------------------ records

@dataclass
class Param:
    kind: str            # positional-only | positional | varargs | keyword-only | varkw
    name: str
    annotation: str = None
    default: str = None


@dataclass
class Definition:
    """One class or function, with everything the tree says about it."""

    qualname: str
    name: str
    kind: str                     # class | function | method | nested function
    lineno: int
    end_lineno: int
    decorators: list = field(default_factory=list)     # [{"text", "kind"}]
    bases: list = field(default_factory=list)
    keywords: dict = field(default_factory=dict)       # {"metaclass": "ABCMeta"}
    params: list = field(default_factory=list)         # [Param]
    returns: str = None
    docstring: str = None
    is_async: bool = False
    is_generator: bool = False
    is_method: bool = False
    is_nested: bool = False
    parent: str = None
    captures: list = field(default_factory=list)       # [{"name","from"}]
    free_globals: list = field(default_factory=list)
    nonlocals: list = field(default_factory=list)
    globals_declared: list = field(default_factory=list)
    complexity: dict = field(default_factory=dict)
    statements: int = 0
    nesting: int = 0
    returns_observed: list = field(default_factory=list)
    returns_none: bool = False
    yields: list = field(default_factory=list)
    awaits: int = 0
    raises: list = field(default_factory=list)
    calls_internal: list = field(default_factory=list)  # [{"name","to","certainty"}]
    calls_external: list = field(default_factory=list)  # [{"name","line","kind"}]
    recursion: dict = field(default_factory=lambda: {"direct": False,
                                                     "mutual": []})
    fields: list = field(default_factory=list)          # class-level AnnAssign
    instance_attributes: list = field(default_factory=list)
    methods: list = field(default_factory=list)         # qualnames
    nested_classes: list = field(default_factory=list)  # qualnames
    side_effects: list = field(default_factory=list)
    patterns: list = field(default_factory=list)        # [{"name","evidence","certainty"}]
    line_notes: list = field(default_factory=list)
    node: ast.AST = field(default=None, repr=False, compare=False)

    # -- rendered forms -----------------------------------------------------
    @property
    def signature(self):
        parts = []
        last_posonly = None
        for p in self.params:
            if p.kind == "positional-only":
                last_posonly = p.name
        star_done = False
        for p in self.params:
            if p.kind == "keyword-only" and not star_done:
                if not any(x.kind == "varargs" for x in self.params):
                    parts.append("*")
                star_done = True
            text = p.name
            if p.annotation:
                text += ": " + p.annotation
            if p.default is not None:
                text += " = " + p.default
            if p.kind == "varargs":
                text = "*" + text
            elif p.kind == "varkw":
                text = "**" + text
            parts.append(text)
            if p.kind == "positional-only" and p.name == last_posonly:
                parts.append("/")
        head = ("async def " if self.is_async else "def ") + self.name
        if self.kind == "class":
            head = "class " + self.name
            parts = list(self.bases) + ["%s=%s" % (k, v)
                                        for k, v in self.keywords.items()]
            if parts:
                head += "(%s)" % ", ".join(parts)
            return head
        ret = (" -> %s" % self.returns) if self.returns else ""
        return "%s(%s)%s" % (head, ", ".join(parts), ret)

    def summary(self):
        return {"qualname": self.qualname, "kind": self.kind,
                "line": self.lineno, "span": self.end_lineno - self.lineno + 1,
                "signature": self.signature, "docstring": self.docstring,
                "complexity": self.complexity.get("cyclomatic", 1),
                "async": self.is_async, "generator": self.is_generator,
                "patterns": [p["name"] for p in self.patterns]}

    def to_dict(self, full=True):
        out = {}
        for f in dataclasses.fields(self):
            if f.name == "node":
                continue
            value = getattr(self, f.name)
            if not full and f.name in ("line_notes", "side_effects",
                                      "instance_attributes", "calls_external"):
                continue
            if isinstance(value, list) and value and dataclasses.is_dataclass(
                    value[0]):
                value = [dataclasses.asdict(v) for v in value]
            out[f.name] = value
        return out


# --------------------------------------------------------------- extraction

def parse(source, filename="<snippet>"):
    """Parse source; return ``(tree, None)`` or ``(None, error_dict)``."""
    try:
        return ast.parse(source, filename), None
    except SyntaxError as exc:
        return None, {"error": "syntax", "line": exc.lineno,
                      "message": "%s (line %s)" % (exc.msg, exc.lineno)}
    except ValueError as exc:
        return None, {"error": "value", "message": str(exc)}


def _decorators(node):
    out = []
    for dec in node.decorator_list:
        if isinstance(dec, ast.Call):
            out.append({"text": _short(describe_expr(dec), 80),
                        "kind": "call"})
        elif isinstance(dec, ast.Attribute):
            out.append({"text": _short(describe_expr(dec), 80),
                        "kind": "attribute"})
        else:
            out.append({"text": _short(describe_expr(dec), 80),
                        "kind": "named"})
    return out


def _params(args):
    out = []
    pos = list(args.posonlyargs) + list(args.args)
    defaults = list(args.defaults)
    offset = len(pos) - len(defaults)

    def add(kind, arg, default):
        out.append(Param(kind=kind, name=arg.arg,
                         annotation=annotation_text(arg.annotation),
                         default=(_short(_unparse(default), MAX_PARAM_TEXT)
                                  if default is not None else None)))

    for i, arg in enumerate(pos):
        kind = "positional-only" if i < len(args.posonlyargs) else "positional"
        add(kind, arg, defaults[i - offset] if i >= offset else None)
    if args.vararg is not None:
        add("varargs", args.vararg, None)
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        add("keyword-only", arg, default)
    if args.kwarg is not None:
        add("varkw", args.kwarg, None)
    return out


def _docstring(node):
    try:
        doc = ast.get_docstring(node, clean=True)
    except TypeError:
        return None
    if not doc:
        return None
    first = doc.strip().splitlines()[0].strip()
    return _short(first, 100) if first else None


class _Extractor:
    def __init__(self, tree, source, filename):
        self.tree = tree
        self.source = source
        self.filename = filename
        self.lines = source.splitlines()
        self.defs = []
        self.class_keys = {(n.name, n.lineno) for n in ast.walk(tree)
                           if isinstance(n, ast.ClassDef)}
        self._scope_maps()

    # -- symtable, for real lexical scoping --------------------------------
    def _scope_maps(self):
        self.parent_of = {}
        self.scope_at = {}
        try:
            top = symtable.symtable(self.source, self.filename, "exec")
        except (SyntaxError, ValueError):
            return

        def rec(scope, parent):
            self.parent_of[id(scope)] = parent
            self.scope_at.setdefault(
                (scope.get_name(), scope.get_lineno()), scope)
            for child in scope.get_children():
                rec(child, scope)

        rec(top, None)

    def _scope_facts(self, node):
        captures, free_globals, nonlocals, globals_declared = [], [], [], []
        for s, _, _ in own_scope(node):
            if isinstance(s, ast.Nonlocal):
                nonlocals.extend(s.names)
            elif isinstance(s, ast.Global):
                globals_declared.extend(s.names)
        scope = self.scope_at.get((node.name, node.lineno))
        if scope is not None:
            for name in sorted(scope.get_frees()):
                if name == node.name:
                    continue        # self-recursion, reported as recursion
                origin = self._enclosing_binding(scope, name)
                if origin is None:
                    free_globals.append(name)
                else:
                    captures.append({"name": name, "from": origin})
            declared = set(globals_declared)
            for name in sorted(scope.get_globals()):
                if name in declared or name in dir(builtins):
                    continue
                if name == node.name:
                    continue        # self-recursion, reported as recursion
                if name not in free_globals:
                    free_globals.append(name)
        return {"captures": captures, "free_globals": free_globals,
                "nonlocals": sorted(set(nonlocals)),
                "globals_declared": sorted(set(globals_declared))}

    def _enclosing_binding(self, scope, name):
        parent = self.parent_of.get(id(scope))
        while parent is not None:
            key = (parent.get_name(), parent.get_lineno())
            if key in self.class_keys:
                parent = self.parent_of.get(id(parent))
                continue
            if name in parent.get_identifiers():
                sym = parent.lookup(name)
                if sym.is_local() or sym.is_parameter():
                    return parent.get_name()
            parent = self.parent_of.get(id(parent))
        return None

    # -- one definition ----------------------------------------------------
    def _make(self, node, parent, in_class):
        name = node.name
        qual = name if parent is None else "%s.%s" % (parent, name)
        if any(d.qualname == qual for d in self.defs):
            qual = "%s#%d" % (qual, node.lineno)
        end = getattr(node, "end_lineno", None) or node.lineno
        if isinstance(node, ast.ClassDef):
            kind = "class"
        elif in_class:
            kind = "method"
        elif parent is not None:
            kind = "nested function"
        else:
            kind = "function"
        facts = self._scope_facts(node) if not isinstance(
            node, ast.ClassDef) else {"captures": [], "free_globals": [],
                                      "nonlocals": [], "globals_declared": []}
        d = Definition(
            qualname=qual, name=name, kind=kind, lineno=node.lineno,
            end_lineno=end, decorators=_decorators(node),
            docstring=_docstring(node), parent=parent,
            is_method=(kind == "method"), is_nested=(kind == "nested function"),
            node=node, **facts)
        if isinstance(node, ast.ClassDef):
            d.bases = [annotation_text(b) for b in node.bases]
            d.keywords = {k.arg: annotation_text(k.value)
                          for k in node.keywords if k.arg}
            for s in node.body:
                if isinstance(s, ast.AnnAssign) and isinstance(
                        s.target, ast.Name):
                    d.fields.append({
                        "name": s.target.id,
                        "annotation": annotation_text(s.annotation),
                        "default": (_short(_unparse(s.value), MAX_PARAM_TEXT)
                                    if s.value is not None else None),
                        "line": s.lineno})
        else:
            d.is_async = isinstance(node, ast.AsyncFunctionDef)
            d.params = _params(node.args)
            d.returns = annotation_text(node.returns)
            self._function_facts(d, node)
        d.patterns = self._patterns(d, node)
        d.line_notes = notes_for(node)
        return d

    def _function_facts(self, d, node):
        out = own_scope(node)
        d.statements = sum(1 for s, _, _ in out if isinstance(s, ast.stmt))
        d.nesting = max([depth for s, depth, _ in out
                         if isinstance(s, ast.stmt)] or [0])
        nodes = list(_scope_nodes(node))
        d.complexity = _complexity(out, nodes)
        for s, _, _ in out:
            if isinstance(s, ast.Return):
                bare = (s.value is None
                        or (isinstance(s.value, ast.Constant)
                            and s.value.value is None))
                if bare:
                    d.returns_none = True
                else:
                    d.returns_observed.append(describe_expr(s.value))
            elif isinstance(s, ast.Raise):
                d.raises.append(describe_expr(s.exc) if s.exc else "re-raise")
        for n in nodes:
            if isinstance(n, ast.Yield):
                d.is_generator = True
                d.yields.append(describe_expr(n.value))
            elif isinstance(n, ast.YieldFrom):
                d.is_generator = True
                d.yields.append("from " + describe_expr(n.value))
            if isinstance(n, ast.Await):
                d.awaits += 1
        d.returns_observed = d.returns_observed[:8]
        d.raises = sorted(set(d.raises))
        d.yields = d.yields[:8]
        d.side_effects = _side_effects(out)
        d.calls_external = _external_calls(nodes, d)

    # -- patterns, all structural ------------------------------------------
    def _patterns(self, d, node):
        pats = []

        def add(name, evidence, certainty="certain"):
            pats.append({"name": name, "evidence": evidence,
                         "certainty": certainty})

        if d.decorators:
            add("decorated", "decorators: " + ", ".join(
                x["text"] for x in d.decorators))
            if any(x["kind"] == "call" for x in d.decorators):
                add("decorator-factory",
                    "a decorator is itself a call, so it takes arguments")
        if d.is_async:
            add("async", "async def" if d.kind != "class" else "async")
        if d.is_generator:
            lines = sorted({str(n.lineno) for n in _scope_nodes(node)
                            if isinstance(n, (ast.Yield, ast.YieldFrom))})
            add("generator", "yield at line(s) " + ", ".join(lines)
                if lines else "yield present")
        if d.is_async and d.is_generator:
            add("async-generator", "async def with yield")
        if d.captures:
            add("closure", "captures " + ", ".join(
                "%s from %s" % (c["name"], c["from"]) for c in d.captures))
        if d.free_globals:
            add("global-read", "references module-level names: "
                + ", ".join(d.free_globals))
        if d.globals_declared or d.nonlocals:
            add("global-state", "declares global %s / nonlocal %s" % (
                d.globals_declared, d.nonlocals))
        if d.parent and d.kind != "method":
            add("nested-definition", "defined inside %s" % d.parent)
        if any(isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp,
                              ast.GeneratorExp)) for n in _scope_nodes(node)):
            add("comprehension", "contains a comprehension")
        if any(isinstance(n, (ast.With, ast.AsyncWith)) for n in _scope_nodes(node)):
            add("context-manager", "contains a with block")
        if any(isinstance(n, ast.Try) for n in _scope_nodes(node)):
            add("exception-handling", "contains try/except")
        if any(isinstance(n, ast.Match) for n in _scope_nodes(node)):
            add("match-statement", "contains match/case")
        if any(isinstance(n, ast.NamedExpr) for n in _scope_nodes(node)):
            add("walrus", "contains := ")
        if any(isinstance(n, ast.Lambda) for n in _scope_nodes(node)):
            add("lambda", "contains a lambda")
        if any(p.kind in ("varargs", "varkw") for p in d.params):
            add("variadic-parameters", "has *args or **kwargs")
        if any(p.kind == "keyword-only" for p in d.params):
            add("keyword-only-parameters", "has keyword-only parameters")
        if d.returns or any(p.annotation for p in d.params):
            add("type-annotated", "annotations present")
        if isinstance(node, ast.ClassDef):
            if d.bases:
                add("inheritance", "bases: " + ", ".join(d.bases))
            if len(d.bases) > 1:
                add("multiple-inheritance", "bases: " + ", ".join(d.bases))
            if "metaclass" in d.keywords:
                add("metaclass", "metaclass=%s" % d.keywords["metaclass"])
            if d.fields:
                add("class-fields", "annotated class attributes: "
                    + ", ".join(f["name"] for f in d.fields))
            if d.nested_classes:
                add("nested-classes", "nests " + ", ".join(d.nested_classes))
        return pats


def _note(node, depth, path, category, text):
    return {"line": getattr(node, "lineno", 0),
            "end_line": getattr(node, "end_lineno", None)
            or getattr(node, "lineno", 0),
            "depth": depth, "block": "/".join(path) or "body",
            "category": category, "text": _short(text)}


def notes_for(node):
    """Statement-level notes for one scope, nested blocks included."""
    notes = []
    for s, depth, path in own_scope(node):
        if isinstance(s, ast.ExceptHandler):
            text = "handles %s" % (
                describe_expr(s.type) if s.type else "any exception")
            if s.name:
                text += " as %s" % s.name
            notes.append(_note(s, depth, path, "exception", text))
            continue
        if isinstance(s, ast.match_case):
            text = "matches %s" % _pattern_text(s.pattern)
            if s.guard is not None:
                text += " if %s" % describe_expr(s.guard)
            # match_case is not a statement and carries no lineno; anchor the
            # note on its pattern and end it at the case body's last line.
            note = _note(s.pattern, depth, path, "match", text)
            if s.body:
                note["end_line"] = getattr(s.body[-1], "end_lineno",
                                           note["line"])
            notes.append(note)
            continue
        category, text = describe_stmt(s)
        notes.append(_note(s, depth, path, category, text))
    return notes


def _pattern_text(pattern):
    try:
        return _short(ast.unparse(pattern), 60)
    except Exception:
        return type(pattern).__name__


def describe_stmt(node):
    """``(category, text)`` for one statement, derived from its node type."""
    if isinstance(node, ast.Expr):
        v = node.value
        if isinstance(v, ast.Constant) and isinstance(v.value, str):
            return "docstring", "string literal statement (docstring or no-op)"
        if isinstance(v, ast.Call):
            return "call", "calls %s; result discarded" % describe_expr(v)
        if isinstance(v, ast.Await):
            return "await", "awaits %s" % describe_expr(v)
        if isinstance(v, ast.Yield):
            return "yield", "yields %s" % describe_expr(v)
        if isinstance(v, ast.YieldFrom):
            return "yield", "yields from %s" % describe_expr(v)
        return "expression", "evaluates %s" % describe_expr(v)
    if isinstance(node, ast.Assign):
        targets = ", ".join(describe_expr(t) for t in node.targets)
        return "assign", "binds %s = %s" % (targets, describe_expr(node.value))
    if isinstance(node, ast.AnnAssign):
        text = "declares %s: %s" % (describe_expr(node.target),
                                   annotation_text(node.annotation))
        if node.value is not None:
            text += " = %s" % describe_expr(node.value)
        return "assign", text
    if isinstance(node, ast.AugAssign):
        return "assign", "updates %s by %s %s" % (
            describe_expr(node.target), describe_expr(node.value),
            type(node.op).__name__.lower())
    if isinstance(node, ast.Return):
        return "return", ("returns %s" % describe_expr(node.value)
                          if node.value is not None else "returns (None)")
    if isinstance(node, ast.If):
        return "branch", "branches on %s" % describe_expr(node.test)
    if isinstance(node, ast.For):
        return "loop", "iterates %s over %s" % (
            describe_expr(node.target), describe_expr(node.iter))
    if isinstance(node, ast.AsyncFor):
        return "loop", "async-iterates %s over %s" % (
            describe_expr(node.target), describe_expr(node.iter))
    if isinstance(node, ast.While):
        return "loop", "loops while %s" % describe_expr(node.test)
    if isinstance(node, ast.With):
        items = ", ".join("%s as %s" % (describe_expr(i.context_expr),
                                       describe_expr(i.optional_vars))
                          if i.optional_vars else describe_expr(i.context_expr)
                          for i in node.items)
        return "with", "enters %s" % items
    if isinstance(node, ast.AsyncWith):
        return "with", "async-enters %s" % ", ".join(
            describe_expr(i.context_expr) for i in node.items)
    if isinstance(node, _TRY_TYPES):
        return "try", "guards %d statement(s) with %d handler(s)%s" % (
            len(node.body), len(node.handlers),
            " and a finally block" if node.finalbody else "")
    if isinstance(node, ast.Raise):
        return "raise", "raises %s" % (
            describe_expr(node.exc) if node.exc else "the current exception")
    if isinstance(node, ast.Assert):
        return "assert", "asserts %s" % describe_expr(node.test)
    if isinstance(node, ast.Import):
        return "import", "imports %s" % ", ".join(
            a.name + (" as " + a.asname if a.asname else "") for a in node.names)
    if isinstance(node, ast.ImportFrom):
        return "import", "from %s%s imports %s" % (
            "." * node.level, node.module or "", ", ".join(
                a.name + (" as " + a.asname if a.asname else "")
                for a in node.names))
    if isinstance(node, ast.Global):
        return "state", "declares global %s" % ", ".join(node.names)
    if isinstance(node, ast.Nonlocal):
        return "state", "declares nonlocal %s" % ", ".join(node.names)
    if isinstance(node, ast.Delete):
        return "delete", "deletes %s" % ", ".join(
            describe_expr(t) for t in node.targets)
    if isinstance(node, (ast.Pass, ast.Break, ast.Continue)):
        return type(node).__name__.lower(), type(node).__name__.lower()
    if isinstance(node, ast.Match):
        return "match", "matches %s against %d case(s)" % (
            describe_expr(node.subject), len(node.cases))
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        a = node.args
        n_params = (len(a.posonlyargs) + len(a.args) + len(a.kwonlyargs)
                    + (1 if a.vararg else 0) + (1 if a.kwarg else 0))
        return "definition", "%sdefines %s(%d parameter(s))" % (
            "async " if isinstance(node, ast.AsyncFunctionDef) else "",
            node.name, n_params)
    if isinstance(node, ast.ClassDef):
        return "definition", "defines class %s%s" % (
            node.name, ("(%s)" % ", ".join(annotation_text(b)
                                          for b in node.bases))
            if node.bases else "")
    return type(node).__name__.lower(), type(node).__name__.lower()


def _side_effects(out):
    effects = []

    def add(line, kind, text, certainty="certain"):
        item = {"line": line, "kind": kind, "text": _short(text),
                "certainty": certainty}
        if item not in effects:
            effects.append(item)

    for s, _, _ in out:
        if isinstance(s, ast.Global):
            add(s.lineno, "state", "writes global state: " + ", ".join(s.names))
        elif isinstance(s, ast.Nonlocal):
            add(s.lineno, "state", "writes enclosing state: "
                + ", ".join(s.names))
        elif isinstance(s, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = s.targets if isinstance(s, ast.Assign) else [s.target]
            for t in targets:
                if isinstance(t, (ast.Attribute, ast.Subscript)):
                    add(s.lineno, "mutation",
                        "mutates %s" % describe_expr(t))
        elif isinstance(s, ast.Expr) and isinstance(s.value, ast.Call):
            add(s.lineno, "call", "calls %s for effect; result discarded"
                % describe_expr(s.value), "possible")
        elif isinstance(s, (ast.With, ast.AsyncWith)):
            add(s.lineno, "context", "enters context manager(s): " + ", ".join(
                describe_expr(i.context_expr) for i in s.items), "possible")
        elif isinstance(s, ast.Raise):
            add(s.lineno, "raise", "raises %s" % (
                describe_expr(s.exc) if s.exc else "the current exception"))
        elif isinstance(s, ast.Delete):
            add(s.lineno, "delete", "deletes " + ", ".join(
                describe_expr(t) for t in s.targets))
        elif isinstance(s, ast.Await):
            add(s.lineno, "suspend", "awaits %s" % describe_expr(s.value))
    return effects


def _external_calls(nodes, d):
    bound = {p.name for p in d.params}
    captured = {c["name"] for c in d.captures}
    globals_read = set(d.free_globals)
    for n in nodes:
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            bound.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef,
                            ast.ClassDef)):
            bound.add(n.name)
    out = {}
    for n in nodes:
        if not isinstance(n, ast.Call):
            continue
        callee = describe_expr(n.func)
        root = callee.split(".")[0].split("(")[0]
        if root in bound:
            continue
        if root in captured:
            kind = "captured"
        elif root in globals_read:
            kind = "global"
        elif root in dir(builtins):
            kind = "builtin"
        else:
            kind = "external"
        out.setdefault((callee, kind), []).append(n.lineno)
    return [{"name": name, "kind": kind, "lines": lines[:5]}
            for (name, kind), lines in sorted(out.items())]


def _complexity(out, nodes):
    """Cyclomatic complexity, counted exactly as documented in explain.py.

    Decision points: If, IfExp, For, AsyncFor, While, ExceptHandler and each
    match case add 1; a BoolOp adds len(values) - 1; a comprehension adds 1
    per generator plus 1 per ``if`` filter. The count starts at 1.
    """
    cc = 1
    branches = loops = 0
    for n in nodes:
        if isinstance(n, (ast.If, ast.IfExp)):
            cc += 1
            branches += 1
        elif isinstance(n, (ast.For, ast.AsyncFor, ast.While)):
            cc += 1
            branches += 1
            loops += 1
        elif isinstance(n, ast.ExceptHandler):
            cc += 1
            branches += 1
        elif isinstance(n, ast.BoolOp):
            cc += max(0, len(n.values) - 1)
        elif isinstance(n, ast.comprehension):
            cc += 1 + len(n.ifs)
            loops += 1
        elif isinstance(n, ast.match_case):
            cc += 1
            branches += 1
    returns = sum(1 for s, _, _ in out if isinstance(s, ast.Return))
    return {"cyclomatic": cc, "branches": branches, "loops": loops,
            "returns": returns}


def extract(tree, source, filename="<snippet>"):
    """Every class and function in the tree, flat and in source order."""
    ex = _Extractor(tree, source, filename)
    _walk(ex.tree, None, False, ex)
    resolve_calls(ex.defs)
    ex.defs.sort(key=lambda d: (d.lineno, d.qualname))
    for d in ex.defs:
        if d.kind == "class":
            d.methods = [c.qualname for c in ex.defs
                         if c.parent == d.qualname and c.is_method]
            d.nested_classes = [c.qualname for c in ex.defs
                                if c.parent == d.qualname and c.kind == "class"]
    return ex.defs


def _walk(node, parent, in_class, ex):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            d = ex._make(child, parent, in_class)
            ex.defs.append(d)
            _walk(child, d.qualname, False, ex)
        elif isinstance(child, ast.ClassDef):
            d = ex._make(child, parent, in_class)
            ex.defs.append(d)
            _walk(child, d.qualname, True, ex)
        elif isinstance(child, ast.Lambda):
            continue
        else:
            _walk(child, parent, in_class, ex)


# ------------------------------------------------------------- call graph

def resolve_calls(defs):
    """Fill ``calls_internal`` and ``recursion`` over the extracted set.

    Resolution is deliberately narrow and says so: a bare ``name(...)`` call
    resolves to a definition of that name in the same unit (``possible`` when
    several share it), and ``self.method(...)`` resolves to a method of the
    same class. Anything else is left unresolved rather than assumed.
    """
    by_name = {}
    methods = {}
    class_by_name = {}
    for d in defs:
        by_name.setdefault(d.name, []).append(d.qualname)
        if d.is_method and d.parent:
            methods.setdefault(d.parent, {}).setdefault(
                d.name, []).append(d.qualname)
        if d.kind == "class":
            class_by_name[d.name] = d.qualname
    # Ancestors resolvable inside this unit, so super().x() is a real edge to
    # a parent method instead of a self-loop. Bases are names as written; an
    # unresolvable base is simply not followed.
    bases = {d.qualname: [class_by_name[b.split("[")[0].split(".")[-1]]
                          for b in d.bases
                          if b.split("[")[0].split(".")[-1] in class_by_name]
             for d in defs if d.kind == "class"}

    def ancestors(qual):
        seen, stack = set(), list(bases.get(qual, []))
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(bases.get(cur, []))
        return seen

    edges = {}
    for d in defs:
        internal = []
        node = d.node
        if node is None:
            continue
        # A call to another definition of this unit is internal, not external:
        # _external_calls only knew the definition's own bindings.
        kept = []
        for c in d.calls_external:
            root = c["name"].split(".")[0].split("(")[0]
            if "." in c["name"]:
                # An attribute of a name defined here is not a call of that
                # name: the attribute target cannot be resolved statically.
                if root in by_name:
                    c["kind"] = "unresolved"
                kept.append(c)
                continue
            targets = by_name.get(root, [])
            if targets:
                for t in targets:
                    if t != d.qualname:
                        internal.append(
                            {"name": c["name"], "to": t,
                             "certainty": "certain" if len(targets) == 1
                             else "possible"})
            else:
                kept.append(c)
        d.calls_external = kept
        for n in _scope_nodes(node):
            if not isinstance(n, ast.Call):
                continue
            targets, certainty = [], "certain"
            f = n.func
            if isinstance(f, ast.Name):
                cand = by_name.get(f.id, [])
                if len(cand) > 1:
                    certainty = "possible"
                targets = cand
            elif isinstance(f, ast.Attribute):
                base = f.value
                is_self = (isinstance(base, ast.Name)
                           and base.id in ("self", "cls"))
                is_super = (isinstance(base, ast.Call)
                            and describe_expr(base.func) == "super")
                if is_self:
                    cand = methods.get(d.parent, {}).get(f.attr, [])
                    if len(cand) > 1:
                        certainty = "possible"
                    targets = cand
                elif is_super:
                    cand = []
                    for anc in ancestors(d.parent):
                        cand.extend(methods.get(anc, {}).get(f.attr, []))
                    targets = [t for t in cand if t != d.qualname]
                    certainty = "possible"
            for t in targets:
                if t != d.qualname:
                    internal.append({"name": describe_expr(f), "to": t,
                                     "certainty": certainty})
                edges.setdefault(d.qualname, set()).add(t)
        # dedupe
        seen, uniq = set(), []
        for item in internal:
            key = (item["name"], item["to"])
            if key not in seen:
                seen.add(key)
                uniq.append(item)
        d.calls_internal = uniq
    for d in defs:
        succ = edges.get(d.qualname, set())
        direct = d.qualname in succ
        mutual = []
        if not direct:
            for other in succ:
                if d.qualname in _reach(edges, other):
                    mutual.append(other)
        d.recursion = {"direct": direct, "mutual": sorted(set(mutual))[:5]}


def _reach(edges, start):
    seen, stack = set(), [start]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        stack.extend(edges.get(cur, ()))
    return seen


def by_qualname(defs):
    return {d.qualname: d for d in defs}


def complexity_for(node):
    """The documented cyclomatic count for one scope node."""
    return _complexity(own_scope(node), list(_scope_nodes(node)))


def side_effects_for(node):
    """Structurally certain and possible effects of one scope node."""
    return _side_effects(own_scope(node))
