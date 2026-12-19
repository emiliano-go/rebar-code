# codegen

The subject of this branch: put a repository in front of the byte model and
find out what it can generate for it, and where it stops.

| Module | What it is |
|---|---|
| `codegen_eval.py` | The evaluation harness: conditioned generation over a repository, with hit measurement and the per-condition numbers |
| `codegen_gates.py` | Endpoint acceptance gates at the AST level: a sample counts only if it parses, defines the endpoint, and is grounded in the corpus |
| `codegen_diag.py` | Instrumented greedy generation: what the copy gate did, byte by byte |
| `codegen_diag2.py` | The open-book exam: `ByteIndexV2` retrieval in front of generation, with retrieval quality and gate behaviour recorded |
| `slot_editor.py` | Deterministic-intent slot editing: `slice_lines` plus the slot editor, where a fixed intent leaves the model only the body to fill |
| `shapegen.py` | The general form of the same claim: discovers shapes, slots and tickets in any Python tree, fills the structure on the measured path, and grades the result on a ladder instead of a boolean |
| `codeinspect.py` | Grounded repository inspection behind the MCP tools: AST facts, a bounded call-site scan, text search, symbol lookup and read-only git, plus the base's review/outline/scaffold wrapped over disk targets |
| `server.py` | The MCP stdio server: `code_status`, `code_review`, `code_outline`, `code_explain`, `code_scaffold`, `code_generate`, `code_run`, `code_search`, `code_symbols`, `code_git` as newline-delimited JSON-RPC |
| `server_test.py` | The MCP contract test: handshake, ten tools with schemas and annotations, one round trip per tool, malformed-message survival, and JSON-RPC errors |
| `runner.py` | The code sandbox: disposable workspace, clean environment, `prlimit` caps and bounded capture, bubblewrap mount/pid/network namespaces when the host has them, staged compile/run for compiled snippets, a runtime table with measured memory floors, and policy refusals for shell strings and unallowed network/deps |
| `runner_test.py` | The sandbox's adversarial cases: infinite loop, fork bomb, huge output, writes outside, symlinks, network, stdin, signals, injection, malformed code, env, deps, cleanup, concurrency |
| `runner_bench.py` | Reproducible latency, cap and RSS measurements for the sandbox |
| `proc.py` | Bounded process execution: portable reader threads, output caps without deadlock, a deadline that kills the whole process tree, and signal/exit-code and true-total byte records |
| `proc_test.py` | The process helper's contract, including the group-kill case |
| `serve` | The executable launcher: resolves its own directory, prefers the checkout's `.venv`, puts its `bin/` on PATH, falls back to `python3` |
| `setup.py` | Setup/smoke check: base checkout and pin, base tools, optional torch, checkpoint, retrieval index, model deps and lint engines; `--smoke` round-trips every MCP tool and discovers shapes |
| `cli.py`, `rc` | The same tools as a command line: subcommands, `--json`, git modes (`--staged`, `--staged-diff`, `--changed`, `--diff`) and the exit-code contract hooks and CI read |
| `cli_test.py` | The CLI contract: exit codes, JSON, the git modes, and the pre-commit hook end to end |
| `http_server.py`, `serve-http` | MCP JSON-RPC over HTTP: loopback default, optional bearer token, Host/Origin allowlists, body cap, and `code_run` gated behind `--allow-exec` |
| `http_server_test.py` | The HTTP transport and its guards |
| `lsp.py`, `lsp` | The review as LSP diagnostics: publish on open/save, clear on close, read-only |
| `lsp_test.py` | Framed JSON-RPC, diagnostics, shutdown/exit |
| `hooks/pre-commit` | A ready-to-install git hook: blocks a finding, fails open when the checkout is absent |
| `shapegen_bench.py` | The reproducible before/after measurement for the complex-slot and repair paths, with negative controls; needs no checkpoint |
| `eval_suite.py` | The honest product evaluation: per-category cases with Wilson intervals, held-out/canary/perturbation guards, and a separate model rung that is `na` without a GPU |
| `eval_suite_test.py` | Self-checks for the harness instrument itself: interval, aggregation, AST oracle, fixture integrity, canary and determinism |
| `shapegen_test.py`, `shapegen_complex_test.py` | The recorded-baseline regression suite and the suite for the complex/repair additions |

## From a harness

`codegen/server.py` speaks MCP on stdio, so a session gets the branch's verbs
as tools. Start it with `bash codegen/serve` (or `python3 codegen/server.py`).

| Tool | Backed by |
|---|---|
| `code_status` | `rebar_paths.report()` plus torch, lint engines and base tool paths |
| `code_review` | the base's `rebar_code.review()` |
| `code_outline` | the base's `rebar_code.outline()` |
| `code_explain` | `codeinspect.explain()`, pure AST facts |
| `code_scaffold` | the base's `rebar_code.scaffold_cegis()` |
| `code_generate` | `shapegen.py` discovery and grading, filled through `slot_editor.gen_span` when the model components exist |
| `code_run` | `runner.py`, on `proc.py` for bounded capture |

Every reply is a Markdown summary in `content` and the same fields in
`structuredContent` with a `presentation` slice. A missing linter, torch or
checkpoint is answered as `na` with the reason.

## From a terminal, a hook or an editor

`codegen/rc` is the command line over the same tools, and the surface the
other integrations stand on:

```bash
codegen/rc status
codegen/rc review path/to/file.py           # 0 clean, 1 findings, 3 unavailable
codegen/rc review --staged                 # what a pre-commit hook reviews
codegen/rc review --diff origin/main...HEAD
codegen/rc outline path/to/file.py --json
codegen/rc run --code 'print(1)'
cp codegen/hooks/pre-commit .git/hooks/pre-commit && chmod +x .git/hooks/pre-commit
```

`codegen/lsp.py` serves the review as LSP diagnostics, so any editor gets
them without an MCP client. `codegen/http_server.py` serves the same JSON-RPC
over HTTP when a client cannot spawn a process; its defaults are the security
design: loopback bind, optional bearer token, Host/Origin allowlists, and
`code_run` off unless `--allow-exec`.
| `definitions.py` | Rich definition extraction: every class and function (methods, nested ones, async) with signature, parameter kinds, annotations and defaults, return, docstring, decorators, bases, captures, recursion, complexity, patterns and line notes, from `ast` + `symtable` only |
| `explain.py` | The reader-facing layer over it: `analyze_*`, `outline_*`, `review_*`, `explain_definition`, the optional model phrasing hook, and the CLI |
| `explain_bench.py` | Before/after over the fixture corpus: the base `outline` handler vs this extractor, counts only |

## The general path

`slot_editor.py` is the recorded baseline: four probes, one app file, a
template line range and a slot list per probe. `shapegen.py` removes that
per-probe knowledge. A shape is any function definition sliced out of a tree,
its slots are the single-line statements that carry a literal or a bound name,
its ticket is synthesized from the route and the docstring, and acceptance is
the AST, not a string comparison.

Grading is a ladder, because the rungs fail for different reasons:

| Rung | Claim |
|---|---|
| `parse` | the assembled definition is Python |
| `structure` | the AST matches with every string and number blanked: same statements, calls, attributes, names |
| `literal` | the same with literal values compared too |
| `exact` | the assembled text matches the original text |
| `unchanged` | the fill put back the span it was handed, so nothing was substituted |

Two honest limits are built in rather than papered over. Statements longer
than 96 bytes are not slots, because the model's reach is about 128 and the
anchor has to fit beside the span. A derived function name is a convention
guess (`get_items` for `/items`) and is **not** the name a repository chose
(`list_items`), so the ticket carries the route and the docstring and the name
rung is measured, never assumed.

### Complex definitions and bounded repair

The baseline above sees one line per slot, directly in the body. Two opt-in
paths extend it without changing the recorded baseline:

- `--slot-mode complex` also admits multi-line statements, statements nested
  inside control flow, signature defaults/annotations/return, and class-body
  statements (`--include-classes`, `--kinds ...,class`). Each slot records its
  scope, and the span bound (`MAX_SPAN_COMPLEX`, 160 bytes) is still a probe
  bound tied to the measured reach, not a claim the model can fill it.
- `--repair-budget N` runs a bounded, AST-checked repair: a move reverts a set
  of fills to their original text, moves are ordered by the parse error's line
  and by empty fills, and a move is accepted only when it strictly improves
  the ladder. `--verify-steps` gates every fill with the AST and refuses a
  deletion (an empty replacement of a non-empty span), retrying with
  `--max-attempts` and otherwise reverting. `--step-budget` caps the attempts.

A repair that only puts the original back is reported as `repaired_unchanged`,
never as a hit; `solved` requires the `structure` rung *and* a changed fill.

Coverage mode needs no checkpoint and no GPU:

```bash
python3 codegen/shapegen.py --root /path/to/repo            # what the tree offers
python3 codegen/shapegen.py --root /path/to/repo --model    # fill the slots
python3 codegen/shapegen.py --root /path/to/repo --slot-mode complex \
    --include-classes --kinds route,method,function,class   # complex coverage
python3 codegen/shapegen_bench.py --root /path/to/repo      # before/after table
```


## What lives elsewhere

The corpus builders and the SFT entry point are in `training/`, the probe
batteries and the closed experiments in `research/`, and the decoder CLI in
`scripts/`. Nothing here trains or builds data.

## Explaining code

`explain.py` turns any Python text or file into a structured explanation
without running it. It exists because the base `outline` handler only sees a
module's top level: a class is its name plus method names, a function is its
name plus an argument count, and a complex definition (decorated factory,
async generator, closure over a loop variable, class in a function) loses
exactly the structure that made it worth reading.

```bash
python3 codegen/explain.py path/to/file.py            # the explanation
python3 codegen/explain.py path/to/file.py --outline  # the module map
python3 codegen/explain.py path/to/file.py --review   # findings
python3 codegen/explain.py path/to/file.py --definition Leaf.render
python3 codegen/explain.py --snippet 'def f(x: int = 1) -> int: return x'
python3 codegen/explain.py path/to/file.py --json     # the full report
```

Every report field is a fact from the tree with its line numbers, or the word
`unavailable` with the reason. The full contract, the measured before/after
and the integration points for the code tools are in
[`docs/EXPLAIN.md`](../docs/EXPLAIN.md).

## Import convention

Cross-package imports use the shim at the top of each file:

```python
sys.path.insert(0, os.path.join(HERE, os.pardir, "model"))
```
