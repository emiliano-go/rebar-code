# model

The machinery that turns bytes into next-byte scores in this branch: the seam
onto the base, the graphed decoder, and the open-book index.

| Module | What it is |
|---|---|
| `rebar_paths.py` | Where the files are: resolves the base checkout (`REBAR_HOME`, then the `vendor/rebar` submodule, then a sibling `../rebar`), verifies it against `model/BASE_PIN`, and reports `REBAR_SOURCE`, `REBAR_SKIPPED` and `REBAR_PIN`. Also resolves the checkpoint directory and the base tool sources. Imports no torch, so the setup check runs on a bare interpreter |
| `BASE_PIN` | The one base commit this branch is measured against, as a full SHA |
| `core.py` | The single seam onto the base repo: imports the checkout `rebar_paths` resolved, puts both base layouts on `sys.path` and both `byte_agent` locations, then re-exports the model, the copy machinery and the `textshards` loaders |
| `rebarloop_fast.py` | The graphed static-shape decoder, copied from the base. The body from `dev = "cuda"` onward is byte-identical to the base file; `sync_test.py` enforces that |
| `obindex.py` | `ByteIndexV2`: hash-keyed context anchors with multi-candidate, context-scored retrieval, so a repeated span whose source sits in the same tile still hits |
| `plainshards.py` | Minimal reader for the plain-symbols-v1 shards the retrieval index is stored as: manifest plus memmap windowing. `obindex.prefill_v2` uses it when the base no longer ships `textshards` |
| `core_test.py` | Seam smoke test: v7 loads base plus trained gate from one checkpoint, v6 leaves the gate at identity, sub-chunk timing hits the within-tile repeat the tile-timing wrapper cannot |
| `sync_test.py` | Drift guard: the decoder copy still matches the base body, every seam export resolves, and the checkout, gitlink and `BASE_PIN` name one commit |
| `rebar_paths_test.py` | Seam test on throwaway git repos: `REBAR_HOME` over submodule over sibling, a drifted or incomplete checkout skipped for the reason it reports, sibling-ahead and `REBAR_ALLOW_PIN_DRIFT` kept, gitlink read from mode 160000 only |
| `copyfix2_test.py` | Copy-machinery battery on synthetic CPU data: stream hits, within-tile repeats, gate decisions, short-context retrieval |

The pin is checked once at import. A candidate with no checkout, an
uninitialised submodule, a missing core module or a HEAD that disagrees with
`BASE_PIN` is skipped with that reason; the sibling may be ahead of the pin,
and `REBAR_ALLOW_PIN_DRIFT=1` keeps a drifted checkout for a deliberate A/B
measurement. A fresh clone needs `git submodule update --init`, and the
relative `.gitmodules` URL resolves `vendor/rebar` beside the clone.

## Import convention

These modules import each other by bare name (`import core`), so this
directory has to be on `sys.path`. Modules elsewhere in the repository add it
with the shim at the top of the file:

```python
sys.path.insert(0, os.path.join(HERE, os.pardir, "model"))
```

No `__init__.py` on purpose: the modules are loaded flat, exactly the way the
base loads its own `model/`.
