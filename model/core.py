"""Single seam onto the REBAR core the codegen branch builds on.

The core lives in ``../rebar`` (the standard branch) and is imported here,
so a core change lands in one place instead of in every script:

  * ``Rebar7`` (``v7.py``) — the base byte model with the copy gate folded
    in as an ``nn.Module``. ONE checkpoint (``rebar8_v7.pt``) carries base
    + gate in a single state dict; ``forward_mixed()`` does streaming
    retrieval, gating and exact log-space mixing in-model, while
    ``forward()`` keeps the ``Rebar6`` contract (plain logits) so every
    older eval still runs unchanged.
  * ``copyfix2`` — the streaming copy machinery ``Rebar7`` is built on:
    ``ByteIndex``, ``CopyGate``, ``stream_hits`` (sub-chunk store/retrieve
    timing), the exact mixing helpers, and the farcopy/mqar stream
    builders. The gate module and the mixing math are byte-identical to
    the old ``copyfix.py``; the difference is retrieval timing
    (within-tile repeats at distance >= 16 bytes now hit). Hit-dependent
    numbers measured on the old tile-timing wrapper therefore SHIFT —
    re-measure, do not inherit.
  * ``Rebar6`` — the gate-less base, re-exported for the architecture
    batteries (``widen_test``, ``mem_tokens``) that must not carry copy
    parameters.
  * ``textshards`` (``research/textshards.py``) — the shard loaders the
    corpora are read with.
  * ``rebarloop_fast`` (``FastLoop``, re-exported through this seam) — the
    static-shape graphed decode loop, copied from the standard branch;
    and ``decode()`` — the simple no-cache v7 decode loop (the
    ``decode7`` path) used by this branch's decoder entry point.

Checkpoints: v7 checkpoints load fully (gate included); v6-format
checkpoints (``rebar8_v6_clean.pt`` and the codegen SFT outputs) load the
base and leave the gate at its zero-init identity, which is the clean
base — attach a trained gate with ``load_gate()``.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root


def _usable(root):
    """A base checkout this seam can import from.

    The base moved its modules into ``model/`` on 08/12/26, so a checkout that
    only has the flat layout predates it and cannot serve ``copyfix2``/``v7``.
    """
    return (os.path.isfile(os.path.join(root, "model", "copyfix2.py"))
            or os.path.isfile(os.path.join(root, "copyfix2.py")))


# The core is the base repo, not a copy of it. ``vendor/rebar`` is the
# submodule this branch pins, so a fresh clone builds the same core the branch
# was measured against; ``../rebar`` is the sibling checkout a developer
# working on both at once keeps. ``REBAR_HOME`` overrides both.
#
# A candidate is skipped with its reason recorded rather than used blindly: a
# pin left behind an older base commit would otherwise shadow a working
# checkout and fail with a bare ImportError. ``REBAR_SOURCE`` says which
# checkout won, so a measurement can state what it was measured against.
_CANDIDATES = [
    ("REBAR_HOME", os.environ.get("REBAR_HOME")),
    ("submodule", os.path.join(ROOT, "vendor", "rebar")),
    ("sibling", os.path.join(ROOT, os.pardir, "rebar")),
]
REBAR = None
REBAR_SOURCE = None
REBAR_SKIPPED = []
for _label, _path in _CANDIDATES:
    if not _path or not os.path.isdir(_path):
        REBAR_SKIPPED.append("%s (%s): no such checkout" % (_label, _path))
        continue
    if not _usable(_path):
        REBAR_SKIPPED.append(
            "%s (%s): predates the base's model/ layout, so it has no "
            "copyfix2" % (_label, _path))
        continue
    REBAR, REBAR_SOURCE = os.path.abspath(_path), _label
    break
if REBAR is None:
    raise ImportError(
        "no usable base checkout. Tried %s. Run `git submodule update "
        "--init` (then `--remote` to move the pin to the current base) or set "
        "REBAR_HOME to a rebar checkout."
        % "; ".join(REBAR_SKIPPED))

# Both base layouts go on the path: ``model/`` and ``research/scripts/`` after
# the 08/12 restructure, the flat root and ``research/`` before it, so the
# branch resolves against an older pin and the current base alike.
_BASE_PATHS = [os.path.join(REBAR, "model"),
               os.path.join(REBAR, "research", "scripts"),
               REBAR,
               os.path.join(REBAR, "research")]
for _p in reversed([p for p in _BASE_PATHS if os.path.isdir(p)]):
    sys.path.insert(0, _p)

# ``byte_agent.shards`` (the target dataset) lives in the sibling eclipse
# checkout, not in the base, so it is searched next to either checkout: the
# base's parent when the base is the sibling, and this repo's parent when the
# base is the vendor submodule.
BYTE_AGENT_SRC = os.environ.get("BYTE_AGENT_SRC")
if not BYTE_AGENT_SRC:
    for _parent in (os.path.dirname(REBAR), os.path.dirname(ROOT)):
        _cand = os.path.join(_parent, "eclipse", "src")
        if os.path.isdir(_cand):
            BYTE_AGENT_SRC = _cand
            break
if BYTE_AGENT_SRC and os.path.isdir(BYTE_AGENT_SRC):
    sys.path.insert(0, BYTE_AGENT_SRC)

import torch  # noqa: E402
from copyfix2 import (ByteIndex, CopyGate, farcopy_stream,  # noqa: E402
                      mixed_lp_full, mixed_log_probs, mqar_stream,
                      stream_hits)
from v6 import Rebar6  # noqa: E402
from v7 import Rebar7  # noqa: E402

try:
    from textshards import PlainDataset, PlainWriter  # noqa: E402
except ImportError as _textshards_error:

    class _MissingTextshards:
        """Stand-in so the branch imports without a module the base dropped.

        The base removed ``textshards`` in its 08/12 restructure. Only the
        training corpus builders read shards; the model, decoder and eval
        paths do not, so they keep working and the one caller that needs a
        loader gets the reason instead of an unrelated import failure.
        """

        def __init__(self, *args, **kwargs):
            raise ImportError(
                "textshards.PlainDataset/PlainWriter is not in the base "
                "checkout at %s (%s). The corpus builders need it; the model, "
                "decoder and eval paths do not."
                % (REBAR, _textshards_error))

    PlainDataset = PlainWriter = _MissingTextshards
from v6 import Rebar6  # noqa: E402
from v7 import Rebar7  # noqa: E402
from rebarloop import RebarLoop  # noqa: E402
from v5 import Rebar5  # noqa: E402
from byte_agent.shards import TargetDataset  # noqa: E402

DATA_ROOT = "/data/ornith-byte"
GATE_CKPT = os.path.join(DATA_ROOT, "rebar8_copygate2.pt")   # streaming timing
GATE_CKPT_V1 = os.path.join(DATA_ROOT, "rebar8_copygate.pt")  # tile timing
V7_CKPT = os.path.join(DATA_ROOT, "rebar8_v7.pt")
V6_CKPT = os.path.join(DATA_ROOT, "rebar8_v6_clean.pt")

__all__ = [
    "ByteIndex", "CopyGate", "DATA_ROOT", "GATE_CKPT", "GATE_CKPT_V1",
    "Rebar5", "Rebar6", "Rebar7", "RebarLoop", "PlainDataset", "PlainWriter",
    "TargetDataset", "V6_CKPT", "V7_CKPT", "decode", "farcopy_stream",
    "load_gate", "load_model", "mixed_lp_full", "mixed_log_probs",
    "mqar_stream", "stream_hits",
]


def _default_dev(dev):
    if dev is not None:
        return dev
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(ckpt, dev=None):
    """Load the core model (``Rebar7``) from a checkpoint.

    Returns ``(model, ck)``. A v7 checkpoint loads base + gate together; a
    v6 checkpoint loads the base and leaves ``model.copy_gate`` at its
    zero-init identity (gate off). The model comes back in eval mode with
    parameters frozen — trainers re-enable what they need.
    """
    dev = _default_dev(dev)
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    kw = ck.get("arm_kw", dict(levels=4, gdn2=True, use_index=True,
                               exact_every=4, moe=True, zp=True))
    m = Rebar7(d=128, layers=8, **kw).to(dev)
    sd = {k: v for k, v in ck["model"].items() if k in m.state_dict()}
    m.load_state_dict(sd, strict=False)
    if hasattr(m, "gates") and "gates" in ck:
        for n, v in ck["gates"].items():
            if n in m.gates.names:
                m.gates.open_(n, value=v)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, ck


def load_gate(model, path=None):
    """Attach a trained copy gate to ``model.copy_gate`` and return it.

    ``path`` defaults to the streaming-timing gate (``rebar8_copygate2.pt``,
    trained under ``copyfix2``'s sub-chunk hits), falling back to the v1
    tile-timing gate. Accepts ``{"gate": sd}`` or a bare state dict.
    """
    if path is None:
        path = GATE_CKPT if os.path.exists(GATE_CKPT) else GATE_CKPT_V1
    dev = next(model.parameters()).device
    gk = torch.load(path, map_location=dev, weights_only=False)
    sd = gk["gate"] if isinstance(gk, dict) and "gate" in gk else gk
    model.load_trained_gate(sd)
    gate = model.copy_gate
    gate.eval()
    return gate


def decode(model, ids, n, topk=0, temperature=0.9, index=None, stop=None):
    """Autoregressive byte decode with the copy gate live — the v7 decoder.

    ``ids`` is a 1-D tensor of prompt bytes. A streaming ``ByteIndex``
    carries across steps, so anything the model repeats from the prompt
    (or from its own earlier output) can be written back verbatim through
    the gate. No KV cache: the prefix is recomputed every step, which is
    fine to a few thousand bytes. ``stop`` halts before appending that
    byte value (e.g. 256, the document boundary).

    Returns ``(generated, hits)``: the new byte ids (values >= 256 are
    boundary markers, printed as ``[b]``) and how many prediction
    positions had a copy hit.
    """
    dev = str(ids.device)
    bidx = index if index is not None else ByteIndex(table_bits=16,
                                                     device=dev)
    out = [int(b) for b in ids.tolist()]
    hits = 0
    with torch.no_grad():
        for _ in range(n):
            t = torch.tensor(out, dtype=torch.long, device=ids.device)
            lp, h = model.forward_mixed(t[None], ids_cpu=t,
                                        byte_index=bidx)
            last = lp[0, -1]
            if topk > 0:
                top = torch.topk(last, topk)
                probs = torch.softmax(top.values / temperature, -1)
                nxt = int(top.indices[torch.multinomial(probs, 1)])
            else:
                nxt = int(last.argmax())
            hits += int(h[0, -1]) if h is not None else 0
            if stop is not None and nxt == stop:
                break
            out.append(nxt)
    return out[len(ids):], hits
