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
