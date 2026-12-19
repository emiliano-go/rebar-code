# REBAR-code architecture

Codebase-conditioned generation over the REBAR byte model: a 3.1M-param
byte LM emits grounded FastAPI endpoints conditioned on a real
repository. This document states the architecture of the branch, the
seam, the core it stands on, the decoders, the data path, and the
measurement instruments.

**Layout.** The same shape as the base: `model/` for the seam, the decoder and
the retrieval index, `codegen/` for the branch's own product, `training/` for
the corpora and the one fine-tune, `research/` for the probes and the closed
experiments, `scripts/` for entry points, `docs/` for this record, and
`vendor/rebar` for the pinned base. Each package carries a README with its
module table, and every suite sits next to the module it tests, named
`*_test.py`. `python3 run_suites.py` runs them all.

## 1. Dependency on the base

The standard branch is the `rebar` repo, pinned here as the `vendor/rebar`
submodule with the relative URL `../rebar`, and it owns the network, the
loop, the copy machinery, and the product tools. Nothing here forks it.
`model/BASE_PIN` is the single source of the commit this branch is measured
against, and the gitlink names the same commit.

**One seam.** `model/rebar_paths.py` resolves the base checkout - `REBAR_HOME`,
then `vendor/rebar`, then a sibling `../rebar` - and `model/core.py` imports
the winner and puts both base layouts on
`sys.path`: `model/` and `research/scripts/` after the base's 08/12
restructure, the flat root and `research/` before it, plus the sibling
`eclipse/src` for `byte_agent`. It re-exports what the branch uses:
`Rebar5/6/7`, `RebarLoop`, the copyfix2 machinery, the shard loaders, the
checkpoint constants, and the two loaders plus `decode`. Every script
imports through it; a core change lands in one place.

A candidate is skipped, with the reason kept in `REBAR_SKIPPED`, when it has
no checkout, is an uninitialized submodule, lacks the core modules, or its
HEAD disagrees with `model/BASE_PIN`; `REBAR_SOURCE` names the one in use and
`REBAR_PIN` reports its HEAD against the pin. A sibling checkout that is
*ahead* of the pin is accepted (a developer working on both repositories
keeps it ahead); `REBAR_ALLOW_PIN_DRIFT=1` keeps any other checkout for a
deliberate A/B run and still records the drift. `textshards` is imported
optionally for the same reason both layouts are handled: the base dropped
that module in the 08/12 restructure. The model, decoder and eval paths stay
importable without it, and `model/plainshards.py` reads the plain shards the
retrieval index is stored as, so prefill keeps working too; only the training
corpus builders need the original writer.

**Moving the pin.** Put the parent commit in `model/BASE_PIN`, update
`vendor/rebar` to that commit, and commit the gitlink and `BASE_PIN`
together. `git submodule update --init` checks out the recorded gitlink;
`git submodule update --remote vendor/rebar` follows the parent branch's tip
in the submodule checkout, but it updates neither `BASE_PIN` nor the gitlink.
A checkout at another commit is skipped with the reason in `REBAR_SKIPPED`;
`REBAR_ALLOW_PIN_DRIFT=1` keeps it for a deliberate A/B run and still
records the drift in `REBAR_PIN`. `python3 codegen/setup.py` reports all
three (checkout, pin, gitlink) and fails when they disagree.

**One copied file.** `model/rebarloop_fast.py` is a copy of the base decoder
whose loop body is required to stay byte-identical, only its import
block differs (it goes through the seam). `model/sync_test.py` enforces this
from the `dev = "cuda"` marker onward, and checks every seam export
still resolves, so drift between the repos fails loudly instead of
silently.

## 2. The core

- `Rebar7` (`v7.py` in the base) is `Rebar6` with the copy gate folded in
  as an `nn.Module`; `forward()` keeps the plain-logits contract and
  `forward_mixed()` does streaming retrieval, gating, and exact
  log-space mixing in-model. `load_trained_gate()` maps a standalone
  gate checkpoint onto `copy_gate.*`.
- The copy machinery is **copyfix2**: `ByteIndex`, `CopyGate`,
  `stream_hits` with sub-chunk store/retrieve timing, and the mixing
  helpers. `CopyGate`, `mixed_log_probs` and `ByteIndex` are
  byte-identical to the retired `copyfix.py` tile-timing
  wrapper; the timing is the only behavioural delta, so hit-dependent
  numbers must be re-measured, not inherited.
- Checkpoints under `/data/ornith-byte/`: `rebar8_v7.pt` (base + gate in
  one state dict), `rebar8_v6_clean.pt` (clean base), and the gate
  checkpoints `rebar8_copygate2.pt` (streaming timing, the default) and
  `rebar8_copygate.pt` (tile timing).

**Seam policy.** `load_model` always builds `Rebar7`: a v7 checkpoint
comes back with its trained gate, a v6 checkpoint leaves
`copy_gate` at its zero-init identity, the clean base.
`research/widen_test.py` and `research/mem_tokens.py` deliberately stay on the gate-less
`Rebar6`, because their batteries must not carry copy parameters.

## 3. Decoders

| path | role |
|---|---|
| `model/rebarloop_fast.py` | The graphed byte loop: static-shape ring KV, masked 64-slot bank, copy gate live per step; `load_model` there dispatches the architecture from the checkpoint itself (v5/v6/v7), which older SFT checkpoints need |
| `scripts/decode7.py` | The simple no-cache decoder: greedy/top-k over `core.decode`, a streaming `ByteIndex` carried across steps |

`codegen_eval.greedy_sample` and `codegen_diag2.greedy_sample_v2` are
**not** decoders: they are per-mode instruments (cold / trainidx /
streamidx, and the v2 open-book path) that gate externally to isolate
each retrieval mode. They keep their hand-rolled loops on purpose.

## 4. Data and retrieval

- `training/codegen_corpus.py`, `training/codegen_corpus2.py`, `training/codegen_corpus3.py` build
  the corpora (`PlainWriter` shards, the v3 one venv-inclusive);
  `training/codegen_sft.py` fine-tunes from `rebar8_v6_clean.pt`.
- `model/obindex.py` is the branch-owned retrieval index (`ByteIndexV2`:
  hash-keyed anchors, multi-candidate, context-scored), independent of
  the base's `ByteIndex`.
- `model/plainshards.py` is the reader half of the plain-symbols-v1 shard
  format, used by `obindex.prefill_v2` when the base does not ship
  `textshards`.

## 5. Measurement

`codegen/codegen_eval.py` is the harness (conditioned generation and hit
measurement, per-mode); `codegen/codegen_gates.py` gates acceptance at the AST
level; `codegen/codegen_diag.py`, `codegen/codegen_diag2.py`, `research/build_probes3.py`,
`research/codegen_probes2.py`, `training/codegen_samples_to_jsonl.py` are the probe and
diagnostic batteries. `codegen/slot_editor.py` is the deterministic-intent slot
editor. `codegen/shapegen_bench.py` is the reproducible before/after table for
the complex-slot and repair paths, with negative controls and no checkpoint.

## 6. MCP server

`codegen/server.py` serves the branch's tools over MCP on stdio
(newline-delimited JSON-RPC 2.0, one object per line, nothing else on
stdout). `codegen/serve` is the executable launcher the harness spawns: it
resolves its own directory, prefers a `.venv` inside the checkout, and falls
back to `python3`. It puts the chosen interpreter's `bin/` on PATH, and the
server itself names its interpreter for pyflakes (`REBAR_VERIFY_PYTHON`) and
prepends its own `bin/` to PATH, so a tool installed in the venv is not
reported missing just because the venv was never activated.

| Tool | Backed by |
|---|---|
| `code_status` | `rebar_paths.report()` plus this process's torch, lint engines and base tool paths |
| `code_review` | the base's `tool_system/rebar_code.py` `review()` over a disk target or a tree |
| `code_outline` | the base's `outline()` |
| `code_explain` | `codeinspect.explain()`, pure AST facts and a bounded call-site scan |
| `code_scaffold` | the base's `scaffold_cegis()`, over a template tree on disk |
| `code_generate` | `codegen/shapegen.py` discovery and grading, filling through `slot_editor.gen_span` when the model components exist |
| `code_run` | `codegen/runner.py`: a disposable workspace, bubblewrap mounts when available, `prlimit` caps, staged compile/run snippets across the runtime table, and `codegen/proc.py` for bounded capture |
| `code_run` | `codegen/runner.py`: a disposable workspace, bubblewrap mounts when available, `prlimit` caps, and `codegen/proc.py` for bounded capture |
| `code_search` | `codeinspect.search()`: bounded text/regex walk with a binary probe, glob filter and explicit truncation |
| `code_symbols` | `codeinspect.symbols()`: one parse per file for definitions and call sites, with the scope bounded and caps reported |
| `code_git` | `codeinspect.git()`: a closed set of read-only git actions, argv echoed, output bounded, pathspec inside the repository |

Each tool declares an input schema and an output schema, and every reply
carries a Markdown summary in `content` plus the same fields in
`structuredContent` with a `presentation` slice. A tool error is `isError`
content, not a dead session; an absent component is `na` with the reason.
`codegen/setup.py --smoke` runs the round trip, `codegen/server_test.py` is
the contract test.

## 7. Verification

| check | what it proves |
|---|---|
| `model/core_test.py` | the seam loads both checkpoint generations; the gate is trained in v7 and identity in v6; sub-chunk timing hits the within-tile repeat the tile wrapper cannot; gate output and exact mixing are sane |
| `model/sync_test.py` | the decoder copy matches the base body, every seam export resolves, and the checkout, gitlink and `BASE_PIN` name one commit |
| `model/rebar_paths_test.py` | the resolver's order and its refusal reasons: `REBAR_HOME` over submodule over sibling, pin mismatch skipped, sibling-ahead and `REBAR_ALLOW_PIN_DRIFT` kept, gitlink read from mode 160000 only |
| `model/copyfix2_test.py` | the branch-owned retrieval index passes its correctness battery |
| `codegen/server_test.py` | the MCP contract: handshake, seven tools with schemas, one real round trip per tool with a `presentation` slice, and JSON-RPC errors for a bad tool, a missing argument and an unknown method |
| `codegen/runner_test.py` | the sandbox against adversarial cases and runtime coverage: deadline, output cap, memory cap, fork bomb, write outside, symlink escape, private `/tmp`, network block and opt-in, stdin, signals, shell injection, malformed code, env sanitization, deps, every available language, pytest/unittest/node/go/cargo/shell/SQL test commands, sandbox policy, toolchain mounts, cleanup, concurrency |
| `codegen/proc_test.py` | the bounded process helper: caps and true totals, stdin forms, timeout, process-group kill, signal naming, cwd/env |
| `codegen/shapegen_test.py` | the recorded baseline: discovery, single-line slots, tickets, the ladder |
| `codegen/shapegen_complex_test.py` | complex slots (multi-line, nested, signature, class), bounded repair improves only, the step gate refuses deletions, invalid fills are refused rather than counted |
