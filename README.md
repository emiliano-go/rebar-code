# LOOM-code — the codegen branch

Codebase-conditioned generation over the LOOM byte model: teaching the
3.1M-param byte-level LM to emit grounded FastAPI endpoints conditioned
on a real repository, and measuring every wall it hits.

The model itself and the personal-tool organ live in **`../loom/`**
(the standard branch). This repo depends on it: every script puts
`../loom` on `sys.path` for `v6`, `copyfix`, `runcopyfix`, and
`textshards`, and `~/Documents/GitHub/eclipse/src` for the
`byte_agent` package.

## File roles

| File | Role |
|---|---|
| `codegen_corpus.py` / `codegen_corpus2.py` / `codegen_corpus3.py` | Corpus builders v1-v3 (v3 is venv-inclusive: the FastAPI app plus its installed dependencies) |
| `build_probes3.py`, `codegen_probes2.py` | Probe battery builders/definitions |
| `codegen_samples_to_jsonl.py` | Renders generated samples to JSONL |
| `codegen_sft.py` | SFT fine-tune entry point (from `loom8_v6_clean.pt`, full v6 arm + trained gates) |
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
  `/data/ornith-byte/loom8_mem16.pt`.

## Running

```bash
# corpora, probes, and checkpoints live outside the repo
ls /data/ornith-byte/          # loom8_v6_clean.pt, loom8_copygate.pt,
                               # loom8_mem16.pt, plain/, targets/, runs/
```

Scripts are run directly (`python3 <script>.py>`); each sets its own
`sys.path` to `../loom` and `eclipse/src`. GPU expected (RTX 3070
class). The SFT/eval line starts from the base checkpoint
`/data/ornith-byte/loom8_v6_clean.pt`; copy-gate diagnostics use
`/data/ornith-byte/loom8_copygate.pt`.

## History

The seven original commits (corpus v1 through `mem_tokens`) are
preserved; this README and the path updates to the consolidated
`../loom` location are the eighth.
