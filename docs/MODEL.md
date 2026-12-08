# The model

What this branch runs, what it can generate, and the wall it hits.

## What it is

| | |
|---|---|
| Parameters | 3,079,826 |
| Vocabulary | 260 symbols: bytes 0 to 255, plus BOS, EOS, EOT and PAD |
| Attention | 128 byte window, keys carried across 64 byte tiles |
| Copy gate | folded into the model in `Rebar7`, streaming retrieval in copyfix2 |
| Decoder | `model/rebarloop_fast.py`: static-shape graphed loop, ring KV of 192 slots, 64 slot bank |
| Index | `model/obindex.py`: `ByteIndexV2`, hash-keyed anchors, multi-candidate, context scored |
| Checkpoints | `/data/ornith-byte/rebar8_v7.pt`, `rebar8_v6_clean.pt`, `rebar8_copygate2.pt` |

There is no tokenizer and there is no grammar. A byte string enters, a byte
string comes out, and the copy gate decides which bytes are written verbatim
from the context rather than predicted.

## What it does, and what it refuses to do

It substitutes. A FastAPI endpoint in the corpus supplies a shape: a decorator,
a signature, a body that returns a record. Given that shape nearby in the
context, the model can emit the same shape with a different identifier and a
different string literal, and the result is a valid endpoint because the shape
was valid.

What it refuses is composition, and the refusals are enforced rather than
described:

| Refusal | How it shows up |
|---|---|
| A body that is not in the corpus | never appears: copy and substitute cannot invent a statement |
| A shape longer than its reach | the tail of the template is dropped or the model falls back to a common fragment |
| An ungrounded endpoint | `codegen/codegen_gates.py` fails the sample: a valid endpoint must also be grounded in the corpus |
| A placeholder body | the AST gate rejects a stub, so `pass` or `...` cannot count as a generation |

## Where the wall is

Three numbers explain the whole branch, and all three were measured:

| Quantity | Value |
|---|---|
| Conditioning the model actually uses | about 128 to 192 bytes |
| Available hits with an in-context template | 61 to 97 percent |
| Clean slot the model must fill | about 35 bytes |

The gap between the first and the third is the wall. The information is in the
context and the model does not reach it. Two attempts to move it are in the
tree and neither worked: `research/widen_test.py` measured the reach directly
and went flat, and `research/mem_tokens.py` adds per block recurrent tile
memory, trained as `rebar8_mem16.pt`, without breaking the wall.

The one configuration that sidesteps the wall is decomposition: fix the intent
deterministically and let the model fill only the slot, which is what
`codegen/slot_editor.py` does. That produces a valid, grounded endpoint because
the part requiring reach was removed from the task.

## The general engine

`codegen/shapegen.py` states the branch's positive result generally, so a new
codebase does not need four hand-written probes. Everything the earlier
harness was told by hand is derived from the tree:

| Derived | From | Bound it inherits |
|---|---|---|
| shapes | every function definition, decorators included | Python only; a file that does not parse is skipped and counted |
| slots | single-line body statements carrying a literal or a bound name | one line, at most 96 bytes |
| tickets | the shape's own route and docstring | the derived name is a convention, not the repository's choice |
| acceptance | AST equality with literals blanked, then with literals, then exact text | a composed statement fails at `structure` |

Coverage, measured on two trees:

| Tree | Definitions | Statements | Fillable slots |
|---|---|---|---|
| the FastAPI app | 49 | 186 | 99 |
| the harness source | 77 | 580 | 440 |

The gap between statements and slots is almost entirely multi-line statements
(84 on the app, 118 on the harness tree): a fill that stops at the first
newline cannot reproduce them, so they are excluded rather than counted as
failures. Coverage mode needs no checkpoint and no GPU, which makes it the
first thing to run on any new codebase.

## Limits, stated plainly

- The substitution lands on the wrong span more often than the right one: of
  twelve discovered shapes nothing reproduced the original at `structure`, two
  of thirty-three spans were echoed back unchanged and five were left empty.
  The four hand-picked probes measure 1 of 4 parses on the same checkpoint,
  so derivation did not make the model worse, it made the size of the failure
  visible.
- It generates one endpoint at a time from a prepared context. It does not
  explore a repository, run tests or edit files.
- A hit percentage measured before copyfix2 is not a current number.
  Within-tile repeats at 16 bytes or more now hit, so the old figure is a
  baseline to re-measure.
- The eval is offline over a built corpus. There is no pass@k against a live
  server.
- The copy gate's benefit depends on the corpus containing the answer. A
  corpus that does not contain the shape makes the gate irrelevant.
- Training is one SFT run from `rebar8_v6_clean.pt`. No new architecture is
  trained in this repository.

## What it would take

| Change | Why it is the lever |
|---|---|
| Reach beyond 192 bytes | the information is already in the context; this is the only change that makes a longer template possible |
| Deterministic intent as the default | already works, and removes the part of the task that needs reach |
| A corpus that contains the target shape | makes the gate sufficient for the whole endpoint instead of the slot |
| A retrieval index keyed on the goal shape | would choose which shape to copy; `obindex` scores context, not intent |

The order matters. More corpus without more reach buys availability and not
use; more reach without decomposition asks the model to hold a plan it has no
memory for.

## Load it yourself

```python
import sys
sys.path.insert(0, "model")

import torch
from core import decode, load_model

model, _ck = load_model("/data/ornith-byte/rebar8_v7.pt")
prompt = "@app.get('/items')\ndef list_items():\n    "
ids = torch.tensor(list(prompt.encode("utf-8")), dtype=torch.long)
gen, hits = decode(model, ids, n=200)

text = bytes(b for b in gen if b < 256).decode("utf-8", "replace")
print(hits, text)
```

`decode` returns `(generated, hits)`: the new byte ids, and how many prediction
positions the copy gate served from the context or from earlier output. Values
at or above 256 are boundary markers, not bytes, which is why the snippet
filters them before decoding.

To score the same checkpoint the way the branch does:

```bash
python3 codegen/codegen_eval.py --ckpt /data/ornith-byte/rebar8_v7.pt \
        --modes cold,trainidx,streamidx
```

## Where the numbers come from

The two cross entropy figures are `codegen_eval.py` scores on the branch's
corpus, one per retrieval mode, so they are comparable only to other runs of
the same harness on the same corpus. The reach and hit figures come from the
probes in `research/`, and their per run detail is in `docs/MEASUREMENTS.md`.

## Provenance

- The model and the copy machinery are the base's `v7.py` and `copyfix2.py`
  through `vendor/rebar`. This branch does not fork either.
- `model/rebarloop_fast.py` is the one copied file, kept byte identical from
  the `dev = "cuda"` marker onward and enforced by `model/sync_test.py`.
- Corpora are built from a checkout of a FastAPI application; the v3 builder
  includes the installed dependencies so that imported library shapes are in
  the conditioning too.
- Checkpoints and corpora live in `/data/ornith-byte/`, outside the
  repository, and are named in every table that uses them.
