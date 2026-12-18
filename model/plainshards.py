"""Minimal reader for the plain-symbols-v1 shards the retrieval index uses.

The pinned base checkout dropped ``textshards`` in its 08/12 restructure, but
``REBAR_MODEL_DIR/plain`` is still written in that on-disk format and
``obindex.prefill_v2`` has to stream it. This is the reader half only, matching
what the shard manifests document:

    manifest.json         {"shards": ["shard-00000", ...], "n_positions": N}
    shard-00000/
        manifest.json     {"n_positions": n}
        symbols.u16       n x uint16   student input symbols
        next_symbols.u16  n x uint16
        doc_ids.i32       n x int32

An item is ``(symbols, None, next_symbols, doc_ids)`` over a fixed ``seq_len``
window: the same tuple the training reader returns, with item 1 None because
plain shards carry no teacher distributions. Only what the index path needs is
implemented; the writer stays in the environment that has textshards.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class PlainDataset:
    """Fixed-length windows over plain shards, read lazily with memmaps."""

    def __init__(self, root, seq_len=1024):
        self.root = Path(root)
        root_manifest = json.loads(
            (self.root / "manifest.json").read_text())
        self.seq_len = seq_len
        self.shards = []
        for name in root_manifest["shards"]:
            directory = self.root / name
            manifest = json.loads(
                (directory / "manifest.json").read_text())
            manifest["path"] = directory
            manifest["n"] = manifest["n_positions"]
            self.shards.append(manifest)
        self.windows = []
        for shard_index, manifest in enumerate(self.shards):
            for start in range(0, manifest["n"] - seq_len + 1, seq_len):
                self.windows.append((shard_index, start))
        self.n_positions = sum(m["n"] for m in self.shards)
        self._mm = {}

    def _maps(self, shard_index):
        if shard_index not in self._mm:
            manifest = self.shards[shard_index]
            directory = manifest["path"]
            n = manifest["n"]
            self._mm[shard_index] = (
                np.memmap(directory / "symbols.u16", dtype=np.uint16,
                          mode="r", shape=(n,)),
                np.memmap(directory / "next_symbols.u16", dtype=np.uint16,
                          mode="r", shape=(n,)),
                np.memmap(directory / "doc_ids.i32", dtype=np.int32,
                          mode="r", shape=(n,)),
            )
        return self._mm[shard_index]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        shard_index, start = self.windows[index]
        symbols, nexts, docs = self._maps(shard_index)
        stop = start + self.seq_len
        return (
            np.asarray(symbols[start:stop], dtype=np.int64),
            None,
            np.asarray(nexts[start:stop], dtype=np.int64),
            np.asarray(docs[start:stop], dtype=np.int64),
        )
