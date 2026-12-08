# codegen

The subject of this branch: put a repository in front of the byte model and
find out what it can generate for it, and where it stops.

| Module | What it is |
|---|---|
| `codegen_eval.py` | The evaluation harness: conditioned generation over a repository, with hit measurement and the per-condition numbers |
| `codegen_gates.py` | Endpoint acceptance gates at the AST level: a sample counts only if it parses, defines the endpoint, and is grounded in the corpus |
| `codegen_diag.py` | Instrumented greedy generation: what the copy gate did, byte by byte |
| `codegen_diag2.py` | The open-book exam: `ByteIndexV2` retrieval in front of generation, with retrieval quality and gate behaviour recorded |
| `slot_editor.py` | Deterministic-intent slot editing: `slice_lines` plus the slot editor, where a fixed intent leaves the model only the body to fill |

## What lives elsewhere

The corpus builders and the SFT entry point are in `training/`, the probe
batteries and the closed experiments in `research/`, and the decoder CLI in
`scripts/`. Nothing here trains or builds data.

## Import convention

Cross-package imports use the shim at the top of each file:

```python
sys.path.insert(0, os.path.join(HERE, os.pardir, "model"))
```
