# REBAR-code architecture

Codebase-conditioned generation over the REBAR byte model: a 3.1M-param
byte LM emits grounded FastAPI endpoints conditioned on a real
repository. This document states the architecture of the branch — the
seam, the core it stands on, the decoders, the data path, and the
measurement instruments.

## 1. Dependency on the base

The standard branch lives in `../rebar` and owns the network, the loop,
the copy machinery, and the product tools. Nothing here forks it.

**One seam.** `core.py` resolves `../rebar`, `../rebar/research`
(`textshards`) and `~/Documents/GitHub/eclipse/src` (`byte_agent`), and
re-exports what the branch uses: `Rebar5/6/7`, `RebarLoop`, the
copyfix2 machinery, the shard loaders, the checkpoint constants, and
the two loaders plus `decode`. Every script imports through it; a core
change lands in one place.

**One copied file.** `rebarloop_fast.py` is a copy of the base decoder
whose loop body is required to stay byte-identical — only its import
block differs (it goes through the seam). `test_sync.py` enforces this
from the `dev = "cuda"` marker onward, and checks every seam export
still resolves, so drift between the repos fails loudly instead of
silently.

## 2. The core

- `Rebar7` (`../rebar/v7.py`) is `Rebar6` with the copy gate folded in
  as an `nn.Module`; `forward()` keeps the plain-logits contract and
  `forward_mixed()` does streaming retrieval, gating, and exact
  log-space mixing in-model. `load_trained_gate()` maps a standalone
  gate checkpoint onto `copy_gate.*`.
- The copy machinery is **copyfix2**: `ByteIndex`, `CopyGate`,
  `stream_hits` with sub-chunk store/retrieve timing, and the mixing
  helpers. `CopyGate`, `mixed_log_probs` and `ByteIndex` are
  byte-identical to the retired `research/copyfix.py` tile-timing
  wrapper; the timing is the only behavioural delta, so hit-dependent
  numbers must be re-measured, not inherited.
- Checkpoints under `/data/ornith-byte/`: `rebar8_v7.pt` (base + gate in
  one state dict), `rebar8_v6_clean.pt` (clean base), and the gate
  checkpoints `rebar8_copygate2.pt` (streaming timing, the default) and
  `rebar8_copygate.pt` (tile timing).

**Seam policy.** `load_model` always builds `Rebar7`: a v7 checkpoint
comes back with its trained gate, a v6 checkpoint leaves
`copy_gate` at its zero-init identity — the clean base.
`widen_test.py` and `mem_tokens.py` deliberately stay on the gate-less
`Rebar6`, because their batteries must not carry copy parameters.

## 3. Decoders

| path | role |
|---|---|
| `rebarloop_fast.py` | The graphed byte loop: static-shape ring KV, masked 64-slot bank, copy gate live per step; `load_model` there dispatches the architecture from the checkpoint itself (v5/v6/v7), which older SFT checkpoints need |
| `decode7.py` | The simple no-cache decoder: greedy/top-k over `core.decode`, a streaming `ByteIndex` carried across steps |

`codegen_eval.greedy_sample` and `codegen_diag2.greedy_sample_v2` are
**not** decoders: they are per-mode instruments (cold / trainidx /
streamidx, and the v2 open-book path) that gate externally to isolate
each retrieval mode. They keep their hand-rolled loops on purpose.

## 4. Data and retrieval

- `codegen_corpus.py`, `codegen_corpus2.py`, `codegen_corpus3.py` build
  the corpora (`PlainWriter` shards, the v3 one venv-inclusive);
  `codegen_sft.py` fine-tunes from `rebar8_v6_clean.pt`.
- `obindex.py` is the branch-owned retrieval index (`ByteIndexV2`:
  hash-keyed anchors, multi-candidate, context-scored), independent of
  the base's `ByteIndex`.

## 5. Measurement

`codegen_eval.py` is the harness (conditioned generation and hit
measurement, per-mode); `codegen_gates.py` gates acceptance at the AST
level; `codegen_diag.py`, `codegen_diag2.py`, `build_probes3.py`,
`codegen_probes2.py`, `codegen_samples_to_jsonl.py` are the probe and
diagnostic batteries. `slot_editor.py` is the deterministic-intent slot
editor.

## 6. Verification

| check | what it proves |
|---|---|
| `test_core.py` | the seam loads both checkpoint generations; the gate is trained in v7 and identity in v6; sub-chunk timing hits the within-tile repeat the tile wrapper cannot; gate output and exact mixing are sane |
| `test_sync.py` | the decoder copy matches the base body, and every seam export resolves |
| `test_copyfix2.py` | the branch-owned retrieval index passes its correctness battery |
