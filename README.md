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
`model/sync_test.py` then fails if the decoder copy has drifted from whatever the
pin points at.

The core is **v7**: `Rebar7` folds the copy gate into the model
(`v7.py` in the base) and one checkpoint (`/data/ornith-byte/rebar8_v7.pt`)
carries base + gate in a single state dict. The copy machinery is
**copyfix2** — streaming sub-chunk retrieval, so a repeat whose source
sits in the same 64-byte tile now hits. The gate module and the mixing
math are byte-identical to the old `copyfix.py`; the timing change moves
hit-dependent numbers, so re-measure rather than inherit the old
wrapper's results.

`research/widen_test.py` and `research/mem_tokens.py` deliberately stay on the gate-less
`Rebar6`: their batteries must not carry copy parameters.

## Layout

Same shape as the base: role packages, each suite next to the module it
tests, one README per package.

| Where | What it holds |
|---|---|
| `model/` | The seam, the graphed decoder, the open-book index, and their three suites — [model/README.md](model/README.md) |
| `codegen/` | The branch's subject: eval harness, endpoint gates, diagnostics, slot editor — [codegen/README.md](codegen/README.md) |
| `training/` | Corpus builders v1-v3, the SFT entry point, sample rendering — [training/README.md](training/README.md) |
| `research/` | Probe batteries and the two closed reach experiments — [research/README.md](research/README.md) |
| `scripts/` | `decode7.py`: the standalone v7 decoder CLI, greedy/top-k through `core.decode` with the streaming copy index carried across steps |
| `docs/` | `ARCHITECTURE.md`, the record |
| `vendor/` | The base repo, as the pinned submodule |

Everything runs from the root: `python3 run_suites.py` for every suite,
`python3 model/sync_test.py` for one.

## What this branch established

- **Attention reach is the binding constraint.** An in-context
  template raises hits to 61–97%, but the trained model only reaches
  ~128–192 bytes of conditioning; the clean slot it must fill is
  ~35 bytes. Widening training (`research/widen_test.py`) went flat.
- **Open-book retrieval works mechanically** (`model/obindex.py`):
  context-scored multi-candidate retrieval and corpus balance lift
  what is *available* to condition on — the wall is the model's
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
