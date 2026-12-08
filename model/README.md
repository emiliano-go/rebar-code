# model

The machinery that turns bytes into next-byte scores in this branch: the seam
onto the base, the graphed decoder, and the open-book index.

| Module | What it is |
|---|---|
| `core.py` | The single seam onto the base repo. Resolves the checkout (`REBAR_HOME`, then the `vendor/rebar` submodule, then a sibling `../rebar`), reports which one won as `REBAR_SOURCE` and which were skipped as `REBAR_SKIPPED`, puts both base layouts on `sys.path` and both `byte_agent` locations, then re-exports the model, the copy machinery and the `textshards` loaders |
| `rebarloop_fast.py` | The graphed static-shape decoder, copied from the base. The body from `dev = "cuda"` onward is byte-identical to the base file; `sync_test.py` enforces that |
| `obindex.py` | `ByteIndexV2`: hash-keyed context anchors with multi-candidate, context-scored retrieval, so a repeated span whose source sits in the same tile still hits |
| `core_test.py` | Seam smoke test: v7 loads base plus trained gate from one checkpoint, v6 leaves the gate at identity, sub-chunk timing hits the within-tile repeat the tile-timing wrapper cannot |
| `sync_test.py` | Drift guard: the decoder copy still matches the base body, and every seam export resolves |
| `copyfix2_test.py` | Copy-machinery battery on synthetic CPU data: stream hits, within-tile repeats, gate decisions |

## Import convention

These modules import each other by bare name (`import core`), so this
directory has to be on `sys.path`. Modules elsewhere in the repository add it
with the shim at the top of the file:

```python
sys.path.insert(0, os.path.join(HERE, os.pardir, "model"))
```

No `__init__.py` on purpose: the modules are loaded flat, exactly the way the
base loads its own `model/`.
