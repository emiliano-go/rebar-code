# research

The probes behind this branch's conclusions, and the two experiments that
closed a line of attack. Nothing here runs in production and nothing outside
this directory imports it.

| Module | What it is |
|---|---|
| `build_probes3.py` | Template-anchored probes: a real endpoint from the app sits in-context and the probe varies one thing at a time |
| `codegen_probes2.py` | Context-rich probes: each prefix ends with ~400 B of the repository so the model has to copy from it |
| `widen_test.py` | Can attention reach be *trained* higher? Closed: no, at this budget |
| `mem_tokens.py` | ARMT-style per-block recurrent memory tokens, the reach experiment that followed |

Both closed experiments deliberately stay on the gate-less `Rebar6`: their
batteries must not carry copy parameters, or the comparison is against a
different model.

## Where the numbers are

These scripts write to `/data/ornith-byte/runs`, next to the corpora they
read, not into the repository. What they established is written up in
`README.md` and `docs/ARCHITECTURE.md` at the root.

## Import convention

Cross-package imports use the shim at the top of each file:

```python
sys.path.insert(0, os.path.join(HERE, os.pardir, "model"))
```
