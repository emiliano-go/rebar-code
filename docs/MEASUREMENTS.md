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

## The arithmetic-reasoning pass, 08/12/26

Question: can 3.1 M byte parameters do multi-step arithmetic, and does a worked
solution in the training text teach the arithmetic or only the shape of one?

Three arms, same core. `codegen/reason_eval.py` generates its own tasks, so the
test is not the training file; answers are exact and every reduction is checked
with Python. Byte CE below is held-out.

| Arm | Corpus | Steps | Held-out byte CE |
| --- | --- | --- | --- |
| code base | none | – | – |
| mixed depths 2-5 | `expr-cot-train`, 24 MB | 4000 | 2.505 → 0.851 at step 250 → **1.196** at 4000 |
| shallow depths 2-3 | `expr-shallow`, 7.8 MB | 1800 | 3.228 → 0.323 at step 150 → **0.2547** at 1800 |

The mixed arm's held-out curve turns upward at step 250 and climbs while train
loss falls to 0.28: it is fitting the file, not the arithmetic. The shallow
arm's falls throughout.

| Arm | d2 | d3 | d4 | d5 | exact chains |
| --- | --- | --- | --- | --- | --- |
| code base | 0/4 | 0/4 | 0/4 | 0/4 | 0/16 |
| mixed, 24 MB | 0/4 | 1/4 | 0/4 | 0/4 | **0/16** |
| shallow, 7.8 MB | **6/6** | **6/6** | 0/6 | 0/6 | **12/24** |

"Exact chain" means the number of reductions printed equals the number the
expression needs and every one is arithmetically true. It is the only column
that cannot be earned by writing more lines, and it is why step precision and
recall are reported as a pair: a model that loops inflates both.

Two failure modes, both structural rather than arithmetic.

The mixed model, at `E (7+7)`, which needs one reduction:

```
S 7+7=14
S 7+7=14
S 14*14=196
ANS 196
```

Every printed line is true and the second reduction does not exist. Precision
1.00, recall 1.00, exact chains 0/4, answer wrong. A copy engine reproduces the
shape of a worked solution, copies an operand into a reduction that the
expression never asked for, and answers consistently with its own fabrication.

The shallow model, at a depth-4 expression needing fifteen reductions:

```
S 4*9=36
S 5+8=13
S 36*13=432
ANS 432          (truth -440)
```

Depths 2 and 3 are exact -- right reductions, right order, right answer, 12 of
12, and every one of them a problem the model did not train on. At depths 4 and
5 (never trained) step precision is 0.94 and 1.00: every reduction it writes is
true, and it stops at a trained chain length and answers from the partial value.

Reading: 3.1 M parameters learn exact multi-step integer arithmetic when the
depths are inside what they can hold, and the boundary is chain-length
extrapolation rather than calculation. Given a mixed curriculum the same
capacity goes into the format instead, which is what 0 exact chains with every
line true looks like from the outside.

Artifacts: `runs/codegen_cot.pt`, `runs/codegen_shallow.pt`, evaluations in
`runs/reason_{base,cot,shallow}.json`, logs beside them. The shallow corpora are
built by `training/codegen_reason_corpus.py`.

## The reasoning-into-codegen pass, 17/12/26

Question: the arithmetic pass says short chains are exact and long ones fail by
chain-length extrapolation, not by calculation. Can codegen use that without a
stronger model?

The design follows from a re-measurement first. `codegen_shallow.pt` on
`codegen/reason_eval.py`, RTX 3070, 64 generated tasks, seed 0:

| Depth | Answer | Exact chain | Step precision | Step recall |
|---|---|---|---|---|
| 2 | 16/16 | 16/16 | 1.00 | 1.00 |
| 3 | 15/16 | 15/16 | 0.98 | 0.98 |
| 4 | 1/16 | 1/16 | 1.00 | 0.43 |
| 5 | 0/16 | 0/16 | 0.96 | 0.19 |

The documented boundary reproduces on this machine: precision stays near 1
while recall collapses, so deep failures are the chain stopping early, not bad
arithmetic. The consequence for codegen is to keep each step short and verify
it, not to ask for a longer chain.

Two general improvements in `codegen/shapegen.py`, both deterministic and both
opt-in so the recorded baseline is byte-identical:

1. **Complex shapes and slots** (`--slot-mode complex`, `--include-classes`):
   multi-line statements, statements nested inside control flow, signature
   defaults/annotations/return, and class-body statements become slots. Shape
   metadata now records async, decorators, return annotation, nesting depth and
   the real qualname (`Store.load`, not `class.load`). The same pass fixed a
   real-tree crash: `textwrap.dedent` leaves a method indented when its
   docstring has unindented lines (25 of 16 299 stdlib definitions), so
   `_dedent_source` strips the definition's own indentation instead.
2. **Bounded AST-checked repair and a verified step loop**
   (`--repair-budget`, `--verify-steps`, `--max-attempts`, `--step-budget`):
   a fill is parsed before it is committed, a deletion is refused even though
   it parses, a retry is bounded, and a failed fill is reverted. After the
   fills, repair tries revert sets ordered by the parse error's line and by
   empty fills, accepting a move only when it strictly improves the ladder.
   A repair that only restores the original is reported `repaired_unchanged`;
   `solved` requires `structure` *and* a changed fill.

Coverage, the same shapes on both sides, `python3 codegen/shapegen_bench.py`
(limit 2000 shapes per tree):

| Tree | Legacy slots | Complex slots | Definitions legacy missed | Multi-line | Nested | Signature |
|---|---|---|---|---|---|---|
| `/usr/lib/python3.14` | 3282 | 8134 | 341 | 314 | 4435 | 305 |
| sibling `rebar` checkout | 4447 | 12009 | 254 | 1002 | 6795 | 440 |
| this checkout | 896 | 2076 | 44 | 287 | 926 | 117 |

"Definitions legacy missed" counts shapes where the baseline found no slot and
the complex derivation found at least one. With classes included and no
statement cap, the stdlib offers 8713 slots and 197 class shapes, the sibling
16205 and 105, this checkout 3409 and 23.

Fills on 60 stdlib shapes (182 slots), deterministic generators, repair budget
0 against 16. `structure`/`literal` are the ladder rungs; `solved` means
structure and at least one changed fill:

| Generator | Structure b=0 | Solved b=0 | Structure b=16 | Solved b=16 | Literal b=16 |
|---|---|---|---|---|---|
| identity (no substitution) | 60/60 | 0 | 60/60 | 0 | 60 |
| empty | 0/60 | 0 | 60/60 | 0 | 60 |
| mutant (every other slot deleted) | 0/60 | 0 | 60/60 | 0 | 60 |
| literal (one literal changed) | 52/60 | 34 | 60/60 | 35 | 25 |
| mixed (half literal, half deleted) | 15/60 | 9 | 60/60 | 32 | 28 |
| invalid (`def (` only) | 0/60 | 0 | 60/60 | 0 | 60 |

Reading the two halves honestly. For `empty`, `mutant` and `invalid`, the 60/60
at b=16 is repair putting the original back: `solved` stays 0 and every slot is
counted unchanged. `mixed` is the case repair is for: it reverts the deletions,
keeps the literal edits, and solved goes 9 to 32 (structure 15/60 to 60/60).
`literal` shows the gate doing its job at b=0: 52/60 structure but only 34
solved, then repair reverts the 8 edits that changed the AST and keeps the 25
literal-level ones. With `--verify-steps` at budget 0 the step gate refuses
every deletion: empty/mutant/invalid end at 60/60 structure, 0 solved; mixed
54/60 and 31 solved. The generators are deterministic stand-ins, not model
samples: they measure the gate and repair mechanics, not generation quality.

Invariants checked by the benchmark, all six passing: determinism (two runs
agree byte for byte), identity never counts as solved, invalid-only is refused,
mixed repair restores the AST gate, and no fill claims solved without the AST
gate.

Honest limits. Complex mode is coverage, not a model claim: the 160-byte span
bound is admitted for discovery but is beyond the measured reach, and the
shapegen model-fill path was not run in this pass because the base checkout no
longer ships `textshards`, which `obindex.prefill_v2` imports for its corpus
loader (`ModuleNotFoundError`, exit 1). The model experiment that was run is
the `reason_eval` re-measurement above. No GPU fill result is claimed.

Commands and exit codes:

```bash
python3 codegen/shapegen_test.py          # SHAPEGEN-DONE 34/34, exit 0
python3 codegen/shapegen_complex_test.py  # SHAPEGEN-COMPLEX-DONE 45/45, exit 0
python3 codegen/shapegen_bench.py --root /usr/lib/python3.14 \
    --root /home/eclipse/Documents/GitHub/rebar --root . \
    --limit 2000 --out /var/tmp/shapegen-bench.json   # BENCH-DONE, exit 0
REBAR_HOME=/home/eclipse/Documents/GitHub/rebar \
  /data/ornith-byte/venv/bin/python codegen/reason_eval.py \
    --ckpt /data/ornith-byte/runs/codegen_shallow.pt \
    --depths 2,3,4,5 --per_depth 16 --out /var/tmp/reason-shallow-full.json
```
### Selection and continuation do not repair the chain-length stop, 18/12/26

Two inference-time repairs were tried on the shallow model at depth 4, where it
stops early with every printed line true. Four tasks, four samples each, all
selectors scored on the same samples:

| selector | exact answer | exact chain |
|---|---|---|
| greedy first sample | 0/4 | 0/4 |
| majority answer (self-consistency) | 0/4 | 0/4 |
| arithmetic verifier | 0/4 | 0/4 |

The verifier prefers a complete checked chain, then one whose printed work is
internally consistent (every reduction true, the answer equal to the last
reduction), then the most complete chain. Step precision stayed 1.00 and recall
0.43 across the samples: every sample stops at the same trained chain length, so
there is nothing for a selector to choose between.

Continuation was tried the other way: strip the premature `ANS` line and decode
again from the accumulated text, up to two rounds, on three tasks. Every round
re-emitted the same `ANS` line and added no reduction. The model treats the
answer line as the end of the document, so this format offers no
in-distribution continuation cue.

Reading: the boundary is a stop, not a doubt. Sampling and re-prompting produce
more documents of the same length; the honest fix is training at the depth (or
a curriculum that does not cap chain length), not a selector. The measurement is
kept because it can be repeated: `codegen/reason_eval.py --samples N --select all`.

## History

The seven original commits (corpus v1 through `mem_tokens`) are
preserved; the README and the path updates to the consolidated base are the
eighth. The migration onto the v7 core through the seam (one checkpoint
carrying base + gate, copyfix2 timing) is the ninth. The tenth moves the flat
files into the base's package layout and removes the two throwaway debugging
helpers.
