"""Shard file format (DESIGN.md section 3): uncompressed ``.npz`` with equal-length arrays.

Keys/dtypes: bb int64[N,12], meta uint8[N,3], move int16[N], result int8[N] (-128 unknown),
q float16[N] (NaN unknown).
"""
from __future__ import annotations

import glob
import os

import numpy as np

SHARD_KEYS = ("bb", "meta", "move", "result", "q")
_DTYPES = {"bb": np.int64, "meta": np.uint8, "move": np.int16, "result": np.int8, "q": np.float16}
_TAILS = {"bb": (12,), "meta": (3,), "move": (), "result": (), "q": ()}


class ShardWriter:
    """Buffers samples and writes ``<out_dir>/<prefix>_<00000>.npz`` every ``shard_size`` samples."""

    def __init__(self, out_dir, prefix, shard_size=1_000_000, shuffle=True, seed=0):
        self.out_dir = str(out_dir)
        self.prefix = prefix
        self.shard_size = int(shard_size)
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.shard_index = 0
        self.total_samples = 0  # samples written to disk so far (flushed shards)
        self.num_added = 0      # samples passed to add()
        self._buf: dict[str, list[np.ndarray]] = {k: [] for k in SHARD_KEYS}
        self._buffered = 0
        os.makedirs(self.out_dir, exist_ok=True)

    def add(self, bb, meta, move, result, q) -> None:
        arrays = {}
        for k, a in zip(SHARD_KEYS, (bb, meta, move, result, q)):
            arrays[k] = np.asarray(a).astype(_DTYPES[k], copy=False).reshape((-1,) + _TAILS[k])
        n = arrays["bb"].shape[0]
        if any(a.shape[0] != n for a in arrays.values()):
            raise ValueError("all arrays must have the same leading dimension")
        if n == 0:
            return
        for k in SHARD_KEYS:
            self._buf[k].append(arrays[k])
        self._buffered += n
        self.num_added += n
        while self._buffered >= self.shard_size:
            self._flush(self.shard_size)

    def _flush(self, n: int) -> None:
        cat = {k: np.concatenate(v) if len(v) > 1 else v[0] for k, v in self._buf.items()}
        head = {k: a[:n] for k, a in cat.items()}
        rest = {k: a[n:] for k, a in cat.items()}
        self._buf = {k: ([rest[k]] if len(rest[k]) else []) for k in SHARD_KEYS}
        self._buffered -= n
        if self.shuffle:
            perm = self.rng.permutation(n)
            head = {k: a[perm] for k, a in head.items()}
        else:
            head = {k: np.ascontiguousarray(a) for k, a in head.items()}
        name = f"{self.prefix}_{self.shard_index:05d}.npz"
        final = os.path.join(self.out_dir, name)
        tmp = os.path.join(self.out_dir, f"{self.prefix}_{self.shard_index:05d}.tmp.npz")
        np.savez(tmp, **head)
        os.replace(tmp, final)
        self.shard_index += 1
        self.total_samples += n

    def close(self) -> None:
        """Flush the remainder (if any) as a final, smaller shard."""
        if self._buffered > 0:
            self._flush(self._buffered)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def list_shards(dirs) -> list[str]:
    """Sorted ``*.npz`` files directly under ``dirs`` (str or list); tmp files excluded."""
    if isinstance(dirs, (str, os.PathLike)):
        dirs = [dirs]
    out: list[str] = []
    for d in dirs:
        out.extend(p for p in glob.glob(os.path.join(os.fspath(d), "*.npz")) if not p.endswith(".tmp.npz"))
    return sorted(out)


def load_shard(path) -> dict[str, np.ndarray]:
    """Load all arrays of a shard into memory."""
    with np.load(path) as z:
        return {k: z[k] for k in SHARD_KEYS}
