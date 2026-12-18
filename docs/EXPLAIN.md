# Explaining code

`codegen/explain.py` turns arbitrary Python source into a structured
explanation without importing, executing or evaluating it. It is the answer to
a narrow question: the base `outline` handler sees a module's top level, so a
class is a name plus method names and a function is a name plus an argument
count. That loses exactly the structure that makes a complex definition worth
reading. This module keeps it.

Two layers:

| Module | Responsibility |
|---|---|
| `codegen/definitions.py` | Extraction: every class and function with its signature, params, return, docs, decorators, bases, async, captures, recursion, complexity, patterns, line notes. `ast` for structure, `symtable` for real lexical scopes. |
| `codegen/explain.py` | Reports and entry points: `analyze_*`, `outline_*`, `review_*`, `explain_definition`, `model_phrase`, `render_text`, the CLI. |
| `codegen/explain_bench.py` | The before/after measurement over the fixture corpus. |

## Quick start

```bash
python3 codegen/explain.py path/to/file.py               # explain a file
python3 codegen/explain.py path/to/file.py --outline     # module map
python3 codegen/explain.py path/to/file.py --review      # findings
python3 codegen/explain.py path/to/file.py --definition Leaf.render
python3 codegen/explain.py path/to/file.py --json        # full report
python3 codegen/explain.py --snippet 'def f(x: int = 1) -> int: return x'
cat file.py | python3 codegen/explain.py --snippet -     # stdin
python3 codegen/explain.py path/to/file.py --root src/   # confine reads
```

From Python:

```python
import explain                                  # codegen/ on sys.path
report = explain.analyze_path("service.py")      # whole file
one = explain.explain_definition(src, "Repo.get")  # one definition
out = explain.outline_source(src)                # the module map
rev = explain.review_source(src, "service.py")   # findings with line numbers
```

Exit codes: `0` when the report is `done` (findings included), `1` for an
error, not-found or ambiguous target, `2` for a usage error.

## The report

`analyze_source` returns:

| Field | Content |
|---|---|
| `module` | docstring or `unavailable`, import list with lines, module patterns |
| `summary` | definitions, classes, functions, methods, nested, async, generators, decorated, closures, recursive, max cyclomatic |
| `complexity` | module cyclomatic count, max over definitions, max block nesting |
| `side_effects` | module-level structural effects |
| `definitions` | one record per class/function (below) |
| `line_notes` | module-level statement notes |
| `limitations` | what this analysis cannot claim, as text |

Each definition record carries: `qualname`, `kind` (`class`, `function`,
`method`, `nested function`), line span, `signature`, `decorators`, `bases`,
`keywords`, `params` (kind, name, annotation, default), `returns`, `docstring`,
`purpose` + `purpose_status`, `is_async`, `is_generator`, `is_method`,
`is_nested`, `parent`, `captures` (name and originating scope), `free_globals`,
`nonlocals`, `globals_declared`, `complexity`, `statements`, `nesting`,
`returns_observed`, `returns_none`, `yields`, `awaits`, `raises`,
`calls_internal`, `calls_external`, `recursion` (`direct`, `mutual`), `fields`,
`instance_attributes`, `methods`, `nested_classes`, `side_effects`,
`patterns`, `line_notes`, and the derived `inputs`, `outputs`,
`control_flow`.

## Complex definitions covered

Every row is detected from the tree, not from a name:

| Construct | What the report shows |
|---|---|
| Class hierarchy | `bases` as written, `keywords` (`metaclass=`), class fields (annotated class attributes), instance attributes (`self.x = ...` with the assigning method), methods, nested classes, decorators |
| Methods | `kind: method`, `parent` is the class, `self`/`cls` as ordinary parameters, `super().m()` resolved to a base method when the base is defined in the unit |
| Async | `is_async`, `awaits`, `async with` / `async for` as blocks, async generators (`async def` + `yield`) |
| Decorators | Each decorator as written plus its kind: `named`, `call` (a factory use such as `retry(times=3)`), `attribute` (`app.get(...)`); stacked decorators are all listed |
| Type hints | Annotation text exactly as written on parameters, returns, class fields and instance attributes; never evaluated |
| Recursion | `direct` and `mutual` partners, resolved through calls inside the unit, including a recursive call inside a comprehension |
| Nested functions | `kind: nested function`, `parent`, and `captures` with the scope each cell comes from (across several levels) |
| Closures | `captures` from `symtable` free variables, `nonlocals`, and `free_globals` for module-level references |
| Generators | `yield` / `yield from`, `is_generator`; a generator *expression* is a comprehension, not a generator function, and is reported that way |
| Comprehensions | `comprehension` pattern plus a generic description (kind, iterable, filter count) |
| Context managers | `with` / `async with` blocks, and a `possible` context side effect |
| Others | `try`/`except`/`finally`, `match`, walrus, lambda, variadic and keyword-only parameters, star imports, `global`/`nonlocal` writes |

Unknown constructs are not guessed: a node this module does not know is
labelled with its node type name (`trystar`, `typealias`) and still walked, so
nothing is silently dropped and nothing is invented.

Cyclomatic complexity is a documented count: start at 1; add 1 for each `if`,
`if` expression, `for`, `async for`, `while`, `except` handler and `match`
case; add `len(values) - 1` for each boolean operator; add 1 per comprehension
generator and 1 per comprehension `if`. It is a static count, not a runtime
measurement.

## Honesty rules

- **Purpose** is the docstring's first line, or `unavailable`. A name is never
  turned into a claimed purpose.
- **Unknown names**: bases, decorators and annotations are shown as written.
  Nothing is imported to resolve them, and no annotation is evaluated.
- **Calls** leaving the unit are `external` (effects unknown), or `unresolved`
  when they are an attribute of a name defined here. Builtins and captured
  names are labelled as such.
- **Effects** are structural: attribute/subscript assignment, discarded calls,
  `with` blocks, `raise`, `global`/`nonlocal`. Each item says whether it is
  certain or only possible. Actual I/O is unknown.
- **The model hook is optional and never a source of facts.** With no
  importable core or no checkpoint, `model_phrase` returns
  `{"status": "unavailable", "reason": ...}` and fabricates nothing; the
  deterministic report is complete on its own.

## Safety

- Only `.py` regular files are read, at most 400 KB, optionally confined to a
  `root` after `realpath` (so a symlink out of the root is refused).
- The source is parsed, never imported or executed, and no file it mentions is
  followed. Suspicious source (`os.system`, `raise SystemExit`, an infinite
  loop) is analysed like any other text; the suite proves no marker file is
  created.
- Long string literals are not echoed: a 120-character constant is described
  as `a string constant (120 chars)`, so a report does not dump file content.

## Integration points for the code tools

`definitions.py` and `explain.py` import no model and no torch at module
level, so a server can use them without a checkpoint. The MCP server landed on
origin/master in `5c06fbd` (`codegen/server.py`, `codegen/serve`,
`codegen/codeinspect.py`); it is owned by another agent and is not edited
here. As of that commit `code_explain` is backed by `codeinspect.explain()`
(module facts plus, for a symbol, its signature, span, enclosing scope and
call sites). This layer is the deeper explanation of the same file:

| Tool | Where it is now | Call from this layer |
|---|---|---|
| `code_explain` | `do_explain` in `server.py` -> `codeinspect.explain(ROOT, target, symbol, scope)` | `explain.explain_path(path, name=symbol, root=ROOT)`; `explain.explain_snippet(text, name)` for inline source; `explain.explain_definition(text, name)` for one definition |
| `code_outline` | base `rebar_code.outline()` | `explain.outline_path(path, root=ROOT)` or `outline_source(text)`; it keeps the base keys `docstring`, `imports`, `classes`, `functions` and adds `definitions`, `counts` |
| `code_review` | base `rebar_code.review()` | `explain.review_path(path, root=ROOT)`; `review_source(text, use_engines=False)` for the deterministic structural subset |
| `code_status` | `rebar_paths.report()` | `explain.analyze_path(path)["summary"]` or `outline_path(path)["counts"]` for the code-side counts |
| `code_scaffold` / `code_generate` | base scaffold, `shapegen` + `slot_editor` | `definitions.extract(tree, source)` + `definitions.by_qualname(defs)` to locate a target and its `Definition.signature` for context; `Definition.to_dict(full=False)` for a compact record |
| Any tool that wants prose | - | `explain.model_phrase(report)` and show its text beside the report, never merged into it |

`codeinspect` already resolves a target against the repository root, so the
wiring can pass the resolved path straight to `explain_path(..., root=ROOT)`
instead of resolving twice. Both modules import side by side in the same
process (`import explain, definitions, codeinspect`), so no name change is
needed.

## Measured before/after

Corpus: the eight fixtures in `codegen/fixtures/` (class hierarchy, async
service, decorator factory, generators, closures, dataclass + typing generics,
recursion, nested class). "Before" is `rebar_code.outline` from the base
checkout, called as the gate calls it. "After" is `explain.outline_source` /
`analyze_source`. Reproduce with:

```bash
python3 codegen/explain_bench.py --base /path/to/rebar
```

Definitions found per fixture, before → after:

| Fixture | Before | After |
|---|---:|---:|
| `async_service.py` | 2 | 6 |
| `class_hierarchy.py` | 3 | 13 |
| `closures.py` | 3 | 6 |
| `dataclasses_typing.py` | 2 | 4 |
| `decorator_factory.py` | 2 | 4 |
| `generators.py` | 4 | 4 |
| `nested_class.py` | 1 | 5 |
| `recursion.py` | 4 | 4 |
| **Total** | **21** | **46** |

What the reports capture over the same corpus:

| Fact | Before | After |
|---|---:|---:|
| Definitions | 21 | 46 |
| Classes | 6 | 9 |
| Methods as first-class definitions | 0 | 16 |
| Signatures | 0 | 46 |
| Definitions with parameter detail | 0 | 35 |
| Return annotations | 0 | 13 |
| Per-definition docstrings | 0 | 12 |
| Undocumented definitions explicitly labelled | 0 | 34 |
| Decorated definitions | 0 | 9 |
| Definitions with bases | 0 | 3 |
| Async definitions distinguishable | 0 | 5 |
| Nested definitions | 0 | 6 |
| Structural patterns recorded | 0 | 85 |
| Line-level notes | 0 | 150 |

The generator fixtures are the one place the definition counts agree: the base
already lists every top-level function there, and none of them is a method or
nested. The structure still differs: the base cannot say which one is a
generator or async, and the explanation can.

The suite:

```bash
python3 codegen/explain_test.py
# ... 318 checks ...
# EXPLAIN-DONE 318/318
```

It proves, among other things, that renaming every identifier in every fixture
changes no structural fact (generality, not fixture-keyed strings), that a
syntax error is an error with its line, that a missing docstring is
`unavailable` rather than inferred, that every statement has a line note, and
that the path reader refuses non-Python, oversized, missing, out-of-root and
symlink-escaping targets.

## Measured limits

- **Python only.** The base outline is Python-only too; JS/TS is not attempted.
- **One file at a time.** No import following, no project graph, no cross-file
  resolution; `root` confines reads, it does not pull in other files.
- **No dynamic semantics.** Recursion is proven only through calls resolvable
  inside the unit; `super()` is followed only through bases defined in the
  unit; dispatch on an arbitrary object is not resolved. No type inference, no
  dataflow, no taint analysis.
- **Purpose is not inferred.** 34 of the 46 corpus definitions have no
  docstring, and the report says so instead of describing them from their
  names.
- **Effects are structural.** A discarded call is `possible`, not a claim
  about what it does.
- **Complexity is static.** The formula above, not a measured path count.
- **The model phrasing hook is unavailable in this environment**: no torch
  installation and no checkpoint are present. It says so with the reason; the
  deterministic path needs neither.
- **Linters are optional.** `review_source` runs `ruff` and `pyflakes` only
  when installed and reports `na: ...` with the reason otherwise; a missing
  linter is never reported as clean.
- **The byte model would not be a code oracle even with a checkpoint.** It is
  a 3.1M-parameter byte model whose measured strength is copying shapes already
  in context. Any phrasing it produces is presentation, and the report never
  depends on it.
