# training

The data this branch conditions on, and the one fine-tune it ran.

| Module | What it is |
|---|---|
| `codegen_corpus.py` | Corpus v1: the harness Python checkout, written to `/data/ornith-byte/plain/harness-*` |
| `codegen_corpus2.py` | Corpus v2: the FastAPI round, the app's own code plus its venv framework so the model sees the library it must call |
| `codegen_corpus3.py` | Corpus v3: app files oversampled x5 and interleaved, the balanced arm |
| `codegen_sft.py` | Condition B: fine-tune the frozen base on one codebase, from `rebar8_v6_clean.pt` |
| `codegen_samples_to_jsonl.py` | Render generated samples into the JSONL shape the gates read |

Corpora and checkpoints land under `/data/ornith-byte`, which is why none of
this is in the repository. The numbers each run produced are in
`research/`.

## Import convention

Cross-package imports use the shim at the top of each file:

```python
sys.path.insert(0, os.path.join(HERE, os.pardir, "model"))
```
