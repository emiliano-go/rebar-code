# REBAR-code — the codegen branch

Codebase-conditioned generation over the REBAR byte model: teaching the
3.1M-param byte-level LM to emit grounded FastAPI endpoints conditioned
on a real repository, and measuring every wall it hits.

The model itself and the personal-tool layer live in the **base repo,
`rebar`**, which this branch pins as the **`vendor/rebar` submodule** so a
clone builds the same core the branch was measured against. Scripts import
it through **`core.py`**, the single seam: it prefers the submodule, falls
back to a sibling `../rebar` checkout, and takes `REBAR_HOME` as an
override; `byte_agent` comes from the sibling `eclipse/src`. The seam
re-exports the model, the copy machinery, and the `textshards` loaders, so
a core change lands in one place, and it reports which checkout it used
(`REBAR_SOURCE`) and which it skipped and why (`REBAR_SKIPPED`). The
architecture of record is `docs/ARCHITECTURE.md`.

**Keeping in sync.** `git submodule update --remote vendor/rebar` moves the
pin to the base's current commit; commit the resulting gitlink to adopt it.
`test_sync.py` then fails if the decoder copy has drifted from whatever the
pin points at.

The core is **v7**: `Rebar7` folds the copy gate into the model
(`v7.py` in the base) and one checkpoint (`/data/ornith-byte/rebar8_v7.pt`)
carries base + gate in a single state dict. The copy machinery is
**copyfix2** — streaming sub-chunk retrieval, so a repeat whose source
sits in the same 64-byte tile now hits. The gate module and the mixing
math are byte-identical to the old `copyfix.py`; the timing change moves
hit-dependent numbers, so re-measure rather than inherit the old
wrapper's results.

`widen_test.py` and `mem_tokens.py` deliberately stay on the gate-less
`Rebar6`: their batteries must not carry copy parameters.

## File roles

| File | Role |
|---|---|
| `core.py` | The single seam onto the v7 core: `load_model` (v7 checkpoint = base + gate, v6 checkpoint = clean base), `load_gate`, the copyfix2 machinery, the `textshards` loaders |
| `test_core.py` | Core smoke test: v7 loads base + trained gate from one checkpoint, v6 leaves the gate at identity, sub-chunk timing hits a within-tile repeat the tile-timing wrapper cannot |
| `test_sync.py` | Drift guard: the decoder copy matches the base body byte-for-byte, and every seam export resolves |
| `rebarloop_fast.py` | The new decoder, copied from the standard branch: static-shape graphed byte loop (`FastLoop`) with ring KV, masked 64-slot bank, and the copy gate live — 9.5e-06 from the eager reference, ~10.6 ms/step at ctx 96 |
| `decode7.py` | Simple no-cache v7 decoder CLI: greedy/top-k generation through `core.decode` with the streaming copy index carried across steps |
| `codegen_corpus.py` / `codegen_corpus2.py` / `codegen_corpus3.py` | Corpus builders v1-v3 (v3 is venv-inclusive: the FastAPI app plus its installed dependencies) |
| `build_probes3.py`, `codegen_probes2.py` | Probe battery builders/definitions |
| `codegen_samples_to_jsonl.py` | Renders generated samples to JSONL |
| `codegen_sft.py` | SFT fine-tune entry point (from `rebar8_v6_clean.pt`, full v6 arm + trained gates) |
| `codegen_eval.py` | Evaluation harness (conditioned generation, hit measurement) |
| `codegen_gates.py` | Endpoint acceptance gates (AST-level: valid endpoint, grounded in the corpus) |
| `codegen_diag.py` / `codegen_diag2.py` | Diagnostics (copy-gate behavior, retrieval quality, decode instrumentation) |
| `obindex.py` | Open-book retrieval index (`ByteIndexV2`: hash-keyed context anchors, multi-candidate context-scored retrieval) |
| `slot_editor.py` | Deterministic-intent slot editing (slice_lines + the slot editor app) |
| `widen_test.py` | Attention-widening experiment (reach training) |
| `mem_tokens.py` | ARMT-style per-block recurrent tile memory — the current line of attack |
| `test_copyfix2.py` | Copy-fix regression test |
| `debug_retrieve.py`, `debug_slot.py` | Retrieval and slot debugging helpers |

## What this branch established

- **Attention reach is the binding constraint.** An in-context
  template raises hits to 61–97%, but the trained model only reaches
  ~128–192 bytes of conditioning; the clean slot it must fill is
  ~35 bytes. Widening training (`widen_test.py`) went flat.
- **Open-book retrieval works mechanically** (`obindex.py`):
  context-scored multi-candidate retrieval and corpus balance lift
  what is *available* to condition on — the wall is the model's
  reach, not the index.
- **Deterministic-intent slots produce a valid grounded endpoint**
  (`slot_editor.py`): if the intent is fixed, the byte model fills
  the slot correctly.
- **`mem_tokens.py`** (HEAD): per-block recurrent tile memory
  (ARMT-style) as the attempt to break the reach wall. Measured run:
  `/data/ornith-byte/rebar8_mem16.pt`.

The numbers above were measured on the old tile-timing wrapper. Under the
v7 / copyfix2 core the retrieval machinery differs (within-tile repeats at
distance ≥ 16 bytes now hit), so they are the historical baseline to
re-measure, not current outputs.

## Running

```bash
# corpora, probes, and checkpoints live outside the repo
ls /data/ornith-byte/          # rebar8_v6_clean.pt, rebar8_copygate.pt,
                               # rebar8_mem16.pt, plain/, targets/, runs/
```

Scripts are run directly (`python3 <script>.py>`); each imports the core
through `core.py`, which resolves the base (submodule, sibling, or
`REBAR_HOME`) and `eclipse/src`. GPU expected (RTX 3070 class). The SFT/eval
line starts from the base checkpoint
`/data/ornith-byte/rebar8_v6_clean.pt`; copy-gate diagnostics use
`/data/ornith-byte/rebar8_copygate.pt`.

## History

The seven original commits (corpus v1 through `mem_tokens`) are
preserved; the README and the path updates to the consolidated `../rebar`
location are the eighth. The migration onto the v7 core through
`core.py` (one checkpoint carrying base + gate, copyfix2 timing) is the
ninth.
