# REBAR-code architecture

Codebase-conditioned generation over the REBAR byte model: a 3.1M-param
byte LM emits grounded FastAPI endpoints conditioned on a real
repository. This document states the architecture of the branch — the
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
submodule, and it owns the network, the loop, the copy machinery, and the
product tools. Nothing here forks it.

**One seam.** `model/core.py` resolves the base checkout - `REBAR_HOME`, then
`vendor/rebar`, then a sibling `../rebar` - and puts both base layouts on
`sys.path`: `model/` and `research/scripts/` after the base's 08/12
restructure, the flat root and `research/` before it, plus the sibling
`eclipse/src` for `byte_agent`. It re-exports what the branch uses:
`Rebar5/6/7`, `RebarLoop`, the copyfix2 machinery, the shard loaders, the
checkpoint constants, and the two loaders plus `decode`. Every script
imports through it; a core change lands in one place.

A candidate is skipped, with the reason kept in `REBAR_SKIPPED`, when it
predates the `model/` layout, so a pin left behind an old base commit cannot
shadow a working checkout and fail with a bare import error; `REBAR_SOURCE`
names the one in use. `textshards` is imported optionally for the same
reason both layouts are handled: the base dropped that module in the 08/12
restructure, and only the training corpus builders need a shard loader, so
the model, decoder and eval paths stay importable.

**Keeping in sync.** `git submodule update --remote vendor/rebar` moves the
pin; commit the gitlink to adopt it.

**One copied file.** `model/rebarloop_fast.py` is a copy of the base decoder
whose loop body is required to stay byte-identical — only its import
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
`copy_gate` at its zero-init identity — the clean base.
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

## 5. Measurement

`codegen/codegen_eval.py` is the harness (conditioned generation and hit
measurement, per-mode); `codegen/codegen_gates.py` gates acceptance at the AST
level; `codegen/codegen_diag.py`, `codegen/codegen_diag2.py`, `research/build_probes3.py`,
`research/codegen_probes2.py`, `training/codegen_samples_to_jsonl.py` are the probe and
diagnostic batteries. `codegen/slot_editor.py` is the deterministic-intent slot
editor.

## 6. Verification

| check | what it proves |
|---|---|
| `model/core_test.py` | the seam loads both checkpoint generations; the gate is trained in v7 and identity in v6; sub-chunk timing hits the within-tile repeat the tile wrapper cannot; gate output and exact mixing are sane |
| `model/sync_test.py` | the decoder copy matches the base body, and every seam export resolves |
| `model/copyfix2_test.py` | the branch-owned retrieval index passes its correctness battery |
