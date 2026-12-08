# Measurements

The dated record behind the README, in the order it was taken. Every number
here was measured on this machine against the checkpoints named in the text;
the checkpoints themselves live outside the repository, in
`/data/ornith-byte/`.

## What this branch established

- **Attention reach is the binding constraint.** An in-context
  template raises hits to 61-97%, but the trained model only reaches
  ~128-192 bytes of conditioning; the clean slot it must fill is
  ~35 bytes. Widening training (`research/widen_test.py`) went flat.
- **Open-book retrieval works mechanically** (`model/obindex.py`):
  context-scored multi-candidate retrieval and corpus balance lift
  what is *available* to condition on, the wall is the model's
  reach, not the index.
- **Deterministic-intent slots produce a valid grounded endpoint**
  (`codegen/slot_editor.py`): if the intent is fixed, the byte model fills
  the slot correctly.
- **`research/mem_tokens.py`** (HEAD): per-block recurrent tile memory
  (ARMT-style) as the attempt to break the reach wall. Measured run:
  `/data/ornith-byte/rebar8_mem16.pt`.

The numbers above were measured on the old tile-timing wrapper. Under the
v7 / copyfix2 core the retrieval machinery differs (within-tile repeats at
distance ≥ 16 bytes now hit), so they are the historical baseline to
re-measure, not current outputs.

## The generalization pass, 08/12/26

Question: is "with the intent fixed, the model fills the slot" a property of
the mechanism, or luck with four hand-written probes?

`codegen/shapegen.py` derives what the probes were told by hand: shapes from
any Python tree, slots from the shapes' own statements, tickets from their
routes and docstrings, acceptance from the AST. Coverage needs no model.

| Coverage | FastAPI app | Harness tree |
|---|---|---|
| Definitions found | 49 | 77 |
| Route shapes / methods | 27 / 0 | 0 / 44 |
| Body statements | 186 | 580 |
| Multi-line statements, not fillable | 84 | 118 |
| Fillable slots | 99 | 440 |
| Shapes with at least one slot | 44 | 69 |

Name derivation is the one intent field that is a convention rather than a
transcription, and it lands 0 of 27: `get_files` is derived for `/api/files`,
where the app writes `list_files`; the same for every route in it. Routes and
docstrings round trip exactly, by construction, so they are not evidence.

Fills: twelve shapes, thirty-three slots, `codegen_fa_bal.pt` with
`rebar8_copygate.pt` over the `fa-full` index, the pairing the baseline uses.

| Rung | Result |
|---|---|
| `parse` | 5 of 12 |
| `structure` | 0 of 12 |
| `literal` | 0 of 12 |
| `exact` | 0 of 12 |
| Spans echoed back unchanged | 2 of 33 |
| Spans left empty | 5 of 33 |

The failure is legible rather than mysterious. For `get_db()` the model
replaced `db = SessionLocal()` with `"""Authenticate a user."""`, a docstring
from a different function in the same file: it substitutes, and it substitutes
the wrong span.

Baseline on the same checkpoint and the same core: 1 of 4 hand-picked probes
parses (`get_stats`); `rename_item`, `search_items` and `share_item` fail. The
"valid grounded endpoint" result recorded above was measured on the older core
and does not reproduce under v7 and copyfix2, which is what the caveat on this
page said to expect.

Reading: the harness generalizes, the substitution does not. Derived slots are
not weaker than hand-picked ones; they are the same wall seen from the other
side. The engine is worth keeping because it turns "what can this model do for
this codebase" into a coverage report that needs no checkpoint and a ladder
that refuses to call a parse a success.

## The training pass, 08/12/26

Question: is the ceiling the 3.1 M parameters, or the 642 KB the branch had
fine-tuned them on?

Measured start, on held-out code (`plain/code-val`, a different corpus from the
harness): base `rebar8_v6_clean.pt` at 5.4005 nats/byte against a uniform 5.545,
and `codegen_fa_bal.pt` (500 steps on 642 KB) at 2.7945. The weights had seen
almost no Python, which is a data gap, not a capacity gap.

Two measurements shaped the loop in `training/codegen_train.py`. The step is
launch-bound, not compute-bound: 0.340 s for 8 rows and 0.342 s for 16 at seq
512, with ~2700 `mm` and 20 000 `mul` launches per step and CPU time six times
the CUDA time. Rows per launch are therefore nearly free and the batch is set by
memory; bf16 autocast is what makes 32 rows fit, at 160 MB/hour against 86. seq
1024 batch 8 costs 0.674 s for the tokens seq 512 batch 16 does in 0.342 s.
`torch.compile` was measured too and is worse here (0.04x).

Two legs, same core and window reader, AdamW with warmup and cosine:

| Leg | Steps | Peak lr | Bytes seen | code-val CE | bits/byte |
|---|---|---|---|---|---|
| 1 | 8000 | 5e-4 | 131 MB | 0.7349 | 1.02 |
| 2 | +5000 | 2.5e-4 | 213 MB | 0.6873 | 0.95 |

The curve in the order it was taken: 1.78 at 4 MB, 1.35 at 16 MB, 1.01 at 33 MB,
0.82 at 70 MB, 0.735 at 131 MB, 0.687 at 213 MB. The marginal gain per byte fell
about elevenfold between the legs, and train loss tracked val throughout (EMA
0.7275 against 0.6873), so the second leg optimised inside capacity rather than
fitting the sample.

The same checkpoints on the harness corpus, cold / trainidx / streamidx:

| Checkpoint | cold | trainidx | streamidx |
|---|---|---|---|
| recorded base (v7) | - | 3.7168 | 3.2349 |
| leg 1 | 1.2769 | 1.0871 | 1.0012 |
| leg 2 | 1.1974 | 1.0360 | 0.9479 |

Streamidx keeps hit rate 0.7017 and copy precision 0.7896 unchanged: the gate is
untouched, so the whole gain is the weights.

Generation, 160 bytes continuing a held-out OpenCL header: `codegen_fa_bal.pt`
returns `# type: ignore` in a loop, while `codegen_big2.pt` continues the
preprocessor — `#if defined(CL_NO_ICD_DISPATCH_EXTENSION_PROTOTYPES)` and a
matching `#  define CL_IC`. The 500-step checkpoint was memorising one project;
the 13 000-step one continues code it has never seen.

Reading: 3.1 M parameters is worth 0.95 bits per byte of held-out code, and the
returns are already falling steeply. A third leg would buy roughly 0.02-0.03
nats, so the next real gain is architectural or a better-matched corpus, not
more of the same data.

Checkpoints: leg 1 `/data/ornith-byte/runs/codegen_leg1.pt`, leg 2
`/data/ornith-byte/runs/codegen_big2.pt`, logs `/data/ornith-byte/runs/codegen_big.jsonl`
and `codegen_leg2.jsonl`.

## Running

```bash
# corpora, probes, and checkpoints live outside the repo
ls /data/ornith-byte/          # rebar8_v6_clean.pt, rebar8_copygate.pt,
                               # rebar8_mem16.pt, plain/, targets/, runs/
```

Scripts run from the repository root (`python3 codegen/codegen_eval.py`), and
each imports the core through `model/core.py`, which resolves the base
(submodule, sibling, or `REBAR_HOME`) and `eclipse/src`. GPU expected
(RTX 3070 class). The SFT/eval line starts from the base checkpoint
`/data/ornith-byte/rebar8_v6_clean.pt`; copy-gate diagnostics use
`/data/ornith-byte/rebar8_copygate.pt`.

## History

The seven original commits (corpus v1 through `mem_tokens`) are
preserved; the README and the path updates to the consolidated base are the
eighth. The migration onto the v7 core through the seam (one checkpoint
carrying base + gate, copyfix2 timing) is the ninth. The tenth moves the flat
files into the base's package layout and removes the two throwaway debugging
helpers.
