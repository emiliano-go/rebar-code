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
| `codeinspect.py` | Grounded repository inspection behind the MCP tools: AST facts and a bounded call-site scan, plus the base's review/outline/scaffold wrapped over disk targets |
| `server.py` | The MCP stdio server: `code_status`, `code_review`, `code_outline`, `code_explain`, `code_scaffold`, `code_generate` as newline-delimited JSON-RPC |
| `server_test.py` | The MCP contract test: handshake, six tools with schemas, one round trip per tool, and JSON-RPC errors |
| `serve` | The executable launcher: resolves its own directory, prefers the checkout's `.venv`, puts its `bin/` on PATH, falls back to `python3` |
| `setup.py` | Setup/smoke check: base checkout and pin, base tools, optional torch, checkpoint, retrieval index, model deps and lint engines; `--smoke` round-trips every MCP tool and discovers shapes |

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

Every reply is a Markdown summary in `content` and the same fields in
`structuredContent` with a `presentation` slice. A missing linter, torch or
checkpoint is answered as `na` with the reason.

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

Coverage mode needs no checkpoint and no GPU:

```bash
python3 codegen/shapegen.py --root /path/to/repo            # what the tree offers
python3 codegen/shapegen.py --root /path/to/repo --model    # fill the slots
```


## What lives elsewhere

The corpus builders and the SFT entry point are in `training/`, the probe
batteries and the closed experiments in `research/`, and the decoder CLI in
`scripts/`. Nothing here trains or builds data.

## Import convention

Cross-package imports use the shim at the top of each file:

```python
sys.path.insert(0, os.path.join(HERE, os.pardir, "model"))
```
