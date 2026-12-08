# REBAR-code

Codebase-conditioned generation over the REBAR byte model. The subject is a
3.1M parameter byte model asked to emit a grounded FastAPI endpoint, given a
real repository in its context, and how far that actually goes.

The answer, measured: it fills a slot whose shape is already in the context,
and it does not compose logic that is not. Its attention saturates somewhere
between 128 and 192 bytes of conditioning while the slot it must fill is about
35 bytes, so the branch works exactly as far as the template fits.

The model lives in the **base repo, `rebar`**, pinned here as the
**`vendor/rebar` submodule** so a clone builds the same core the branch was
measured against. Scripts import it through **`model/core.py`**, the single
seam: it prefers the submodule, falls back to a sibling `../rebar` or
`REBAR_HOME`, records which checkout it used (`REBAR_SOURCE`) and which it
skipped and why (`REBAR_SKIPPED`). `byte_agent` comes from the sibling
`eclipse/src`. The architecture of record is
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md); the dated numbers are in
[`docs/MEASUREMENTS.md`](docs/MEASUREMENTS.md).

The core is **v7**: `Rebar7` folds the copy gate into the model, and one
checkpoint (`/data/ornith-byte/rebar8_v7.pt`) carries base plus gate in a
single state dict. The copy machinery is **copyfix2**, streaming sub-chunk
retrieval, so a repeat whose source sits in the same 64 byte tile now hits.
The gate module and the mixing math are byte identical to the old
`copyfix.py`; the timing change moves hit-dependent numbers, so they are
re-measured rather than inherited.

## What it is good at

- **Corpora from a real repository.** `training/codegen_corpus3.py` packs the
  FastAPI app together with its installed dependencies, so the conditioning
  contains the shapes the model is asked for.
- **Open-book retrieval that works mechanically.** `model/obindex.py` is
  hash-keyed anchors with multi-candidate, context-scored retrieval, and
  corpus balance lifts what is available to condition on. The index is not
  the wall.
- **Deterministic-intent slots, and what they are worth.** With the intent
  fixed, `codegen/slot_editor.py` gives the model only the body to fill.
  Re-measured on the current core, 1 of its 4 hand-picked probes still parses:
  the earlier all-probes result was on the older wrapper and does not
  reproduce.
- **General substitution, not four probes.** `codegen/shapegen.py` discovers
  shapes in any Python tree, derives their slots from their own statements,
  synthesizes the ticket from the route and the docstring, and grades the
  result on a ladder instead of a boolean. On the app it finds 49 definitions
  and 99 fillable statements; on the harness tree, 77 definitions including 11
  methods and 440 slots. Coverage mode needs no checkpoint and no GPU.
- **Measurement that attributes a hit.** `codegen/codegen_eval.py` scores
  cold, `trainidx` and `streamidx` modes separately, so a hit can be
  attributed to retrieval rather than to the model.
- **Acceptance gates at the AST level.** `codegen/codegen_gates.py` checks
  that a sample is a valid endpoint and that it is grounded in the corpus,
  rather than matching strings.

## What it does not do

- **It cannot write logic.** Copy and substitute only. An endpoint whose body
  is not already in the corpus does not appear, at any conditioning length.
- **It cannot name what it writes.** The deterministic ticket derives
  `get_items` for `/items`; the app calls that function `list_items`. The
  route and the docstring round trip exactly, the name is a convention guess,
  and the engine measures the difference instead of hiding it.
- **It cannot fill most statements.** A slot is one line and at most 96 bytes,
  so 99 of the app's 186 statements are fillable and the 84 multi-line ones
  are not: a fill that stops at a newline cannot reproduce them.
- **It cannot reach far.** Conditioning saturates between 128 and 192 bytes
  while the slot is about 35 bytes. An in-context template raises available
  hits to 61 to 97 percent, and the model uses the near end of it.
- **Widening training did not help.** `research/widen_test.py` measured the
  reach directly and went flat; the per-block memory attempt,
  `research/mem_tokens.py`, is the current line of attack and has not broken
  it either.
- **The hit percentages are a historical baseline.** They were measured on the
  tile-timing wrapper. Under copyfix2 within-tile repeats at 16 bytes or more
  now hit, so those numbers are to be re-measured, not quoted as current.
- **It is not an agent.** No repository navigation, no test execution, no
  edit loop. The eval is offline over a prepared corpus.
- **Nothing here trains a new architecture.** One SFT run, starting from
  `rebar8_v6_clean.pt`.

## What it needs to work

| Need | Why |
|---|---|
| A corpus that already contains the target shape | the model substitutes, so the shape must be reachable |
| Conditioning inside the reach, about 128 bytes | longer templates are out of the model's window in practice |
| Deterministic intent, or a short template | this is the configuration that produced grounded endpoints |
| A GPU for training and eval | RTX 3070 class; CPU works but slowly for SFT |
| Checkpoints at `/data/ornith-byte/` | `rebar8_v7.pt`, `rebar8_v6_clean.pt`, `rebar8_copygate2.pt` |

## Quick start

```bash
git clone --recurse-submodules https://github.com/emiliano-go/rebar-code
cd rebar-code
python3 run_suites.py
```

That runs the four suites without touching the corpora: 4 of 4 on this
machine, about 5 seconds. The evaluation line needs the checkpoints and a GPU;
step by step in [`docs/QUICKSTART.md`](docs/QUICKSTART.md). What the model can
and cannot substitute, in [`docs/MODEL.md`](docs/MODEL.md).

## How it is built

| | |
|---|---|
| Model | `Rebar7`: base plus copy gate in one checkpoint |
| Vocabulary | 260 byte symbols by identity, no tokenizer |
| Copy machinery | copyfix2, streaming sub-chunk retrieval |
| Decoder | `model/rebarloop_fast.py`, static-shape graphed loop, ring KV of 192 slots |
| Index | `model/obindex.py`, `ByteIndexV2` |
| Eval modes | cold, `trainidx`, `streamidx` |

`model/rebarloop_fast.py` is the one copied file: a copy of the base decoder
whose loop body must stay byte identical, only the import block differs.
`model/sync_test.py` enforces that from the `dev = "cuda"` marker onward and
checks every seam export still resolves, so drift between the repos fails
loudly instead of silently.

## Measured

On this machine, 08/12/26, current tree.

| Under v7 and copyfix2 | Result |
|---|---|
| Cross entropy, `trainidx` | 3.7168 nats per byte |
| Cross entropy, `streamidx` | 3.2349 nats per byte |
| Regression suites | 4 of 4: core smoke, sync guard 24 of 24, copyfix2 0 fails, shapegen 34 of 34 |
| Decoder agreement with the eager reference | max diff 9.5e-06 |
| Decode speed, ctx 96 | about 10.6 to 14 ms per step |

| Generalization pass, 08/12/26 | Result |
|---|---|
| Definitions found, app / harness tree | 49 / 77 |
| Fillable slots, app / harness tree | 99 / 440 |
| Derived function names matching the repository's | 0 of 27 |
| Twelve shapes reaching `parse` / `structure` | 5 / 0 |
| Spans echoed back unchanged / left empty | 2 of 33 / 5 of 33 |
| Hand-picked baseline on the same checkpoint | 1 of 4 parses |

| Historical, on the tile-timing wrapper | Value |
|---|---|
| Available hits under an in-context template | 61 to 97 percent |
| Conditioning the model actually reaches | about 128 to 192 bytes |
| Clean slot it must fill | about 35 bytes |
| Attention widening | flat |

The second table is the baseline the branch started from, not a current
result. Re-measure before quoting it.

## Layout

Same shape as the base: role packages, each suite next to the module it
tests, one README per package.

| Where | What it holds |
|---|---|
| `model/` | The seam, the graphed decoder, the open-book index, and their three suites, [model/README.md](model/README.md) |
| `codegen/` | The branch's subject: eval harness, endpoint gates, diagnostics, slot editor, the general shape engine, [codegen/README.md](codegen/README.md) |
| `training/` | Corpus builders v1 to v3, the SFT entry point, sample rendering, [training/README.md](training/README.md) |
| `research/` | Probe batteries and the two closed reach experiments, [research/README.md](research/README.md) |
| `scripts/` | `decode7.py`, the standalone v7 decoder CLI |
| `docs/` | `ARCHITECTURE.md`, `MODEL.md`, `QUICKSTART.md`, `MEASUREMENTS.md` |
| `vendor/` | The base repo, as the pinned submodule |

Everything runs from the root: `python3 run_suites.py` for every suite,
`python3 model/sync_test.py` for one.

## Configuration

| Variable or flag | Effect |
|---|---|
| `REBAR_HOME` | Which base checkout the seam uses, ahead of the submodule |
| `--ckpt` | Which checkpoint to evaluate or sample from |
| `--mode` | `cold`, `trainidx` or `streamidx`; several scripts accept a list |
| `REBAR_DECODER`, `REBAR_INTENT_CKPT` | Passed through to the base when its product path is used |

Data lives outside the repository, in `/data/ornith-byte/`: checkpoints,
`plain/` corpora, `targets/`, and `runs/`.

## Licence

MIT.
