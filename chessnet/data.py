"""In-memory packed-position dataset + batch samplers (DESIGN.md section 6)."""
from __future__ import annotations

import os
import queue
import threading
import time
import zipfile
from typing import Iterator

import numpy as np
import torch

from .encoding import wdl_from_q
from .shards import list_shards

_KEYS = ("bb", "meta", "move", "result", "q")


def _shard_len(path: str) -> int:
    """Number of rows in a shard, read from the .npy header only (no data read)."""
    with zipfile.ZipFile(path) as zf, zf.open("move.npy") as f:
        ver = np.lib.format.read_magic(f)
        reader = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
        shape, _, _ = reader(f)
    return int(shape[0])


def assign_segments(lens, world_size):
    """Deterministic per-rank lists of (shard_idx, row_start, row_stop).

    More shards than ranks: greedy balance by row count (largest shard first, to the least-loaded
    rank). Fewer shards than ranks: contiguous row-range split of the concatenated rows.
    Every rank can compute every rank's assignment, so no communication is needed.
    """
    if world_size <= 1:
        return [[(i, 0, n) for i, n in enumerate(lens)]]
    out = [[] for _ in range(world_size)]
    if len(lens) >= world_size:
        load = [0] * world_size
        for i in sorted(range(len(lens)), key=lambda i: (-lens[i], i)):
            r = min(range(world_size), key=lambda r: (load[r], r))
            out[r].append((i, 0, lens[i]))
            load[r] += lens[i]
        return [sorted(o) for o in out]
    total = sum(lens)
    for r in range(world_size):
        lo, hi = total * r // world_size, total * (r + 1) // world_size
        off = 0
        for i, n in enumerate(lens):
            a, b = max(lo, off), min(hi, off + n)
            if b > a:
                out[r].append((i, a - off, b - off))
            off += n
    return out


def _subsample_counts(counts, cap):
    """Rows to keep per segment so the total is exactly ``cap`` (same fraction from every segment)."""
    total = sum(counts)
    if cap >= total:
        return list(counts)
    ks, cum, prev = [], 0, 0
    for n in counts:
        cum += n
        cur = cum * cap // total
        ks.append(cur - prev)
        prev = cur
    return ks


def expand_sources(dirs):
    """Normalise a ``dirs`` spec to (paths, source_of_path, source_caps, source_names).

    ``dirs`` is a path or a list whose items are either a path or a mapping ``{dir: PATH, max_positions: N}``
    (``path`` is accepted for ``dir``). ``max_positions`` caps that source alone (global count, i.e. across
    ranks; null/absent = no cap); the dataset-wide ``max_positions`` still applies on top, proportionally.
    """
    if isinstance(dirs, (str, os.PathLike, dict)):
        dirs = [dirs]
    paths, src, caps, names = [], [], [], []
    for item in dirs:
        if isinstance(item, dict):
            d = item.get("dir", item.get("path"))
            if d is None:
                raise ValueError(f"data source {item!r} needs a 'dir' key")
            cap = item.get("max_positions")
        else:
            d, cap = item, None
        sh = list_shards(d)
        if not sh:
            continue
        paths.extend(sh)
        src.extend([len(caps)] * len(sh))
        caps.append(None if cap is None else int(cap))
        names.append(os.fspath(d))
    return paths, src, caps, names


_NP_DT = {torch.int64: np.int64, torch.uint8: np.uint8, torch.int16: np.int16,
          torch.int8: np.int8, torch.float16: np.float16}


class PackedDataset:
    """Whole dataset held as packed tensors on ``device`` (gpu_resident) or in host memory.

    Storage dtypes match the shards on disk (move int16, q float16); batches are widened per batch
    (move -> int64, q -> float32). Host storage is NOT pinned (the pinned caching allocator rounds
    allocations up to powers of two); only the prefetch ring buffers are pinned.

    ``max_positions`` is a cap for THIS dataset instance (callers pass global_cap // world_size). It
    is applied as uniform random subsampling: the same fraction of rows is kept from every shard
    (seeded per shard). Ranks are additionally truncated to the smallest rank's row count (computed
    deterministically on every rank, no collective) so DDP epochs stay in lockstep.

    ``dirs`` items may be ``{dir: PATH, max_positions: N}`` to cap one source (e.g. keep 60M of the eval-DB rows
    while using every self-play row); see ``expand_sources``. The caps are applied first, then the global one.
    """

    def __init__(self, dirs, device, gpu_resident=True, max_positions=None,
                 rank=0, world_size=1, seed=0, prefetch_depth=3, log=print):
        self.device = torch.device(device)
        self.gpu_resident = bool(gpu_resident) or self.device.type != "cuda"
        self.seed = int(seed)
        self.epoch = 0
        self.batch_idx = 0  # batches already consumed in the current epoch (for exact resume)
        self.prefetch_depth = int(prefetch_depth)
        self._gens: dict = {}
        t0 = time.time()
        paths, src_of, src_caps, src_names = expand_sources(dirs)
        if not paths:
            raise FileNotFoundError(f"no .npz shards found in {dirs!r}")
        lens = [_shard_len(p) for p in paths]
        per_rank = assign_segments(lens, max(world_size, 1))
        # per-source caps (global, split evenly over ranks): subsample each source's segments of every rank
        keeps = []
        for segs in per_rank:
            kp = [b - a for _, a, b in segs]
            for sidx, scap in enumerate(src_caps):
                if scap is None:
                    continue
                pos_ = [j for j, (si, _, _) in enumerate(segs) if src_of[si] == sidx]
                if pos_:
                    sub = _subsample_counts([kp[j] for j in pos_], max(scap // max(world_size, 1), 1))
                    for j, k in zip(pos_, sub):
                        kp[j] = k
            keeps.append(kp)
        sizes = [sum(kp) for kp in keeps]
        cap = min(sizes)  # lockstep: every rank trains on the same number of positions
        if max_positions is not None:
            cap = min(cap, max(int(max_positions), 1))
        if cap <= 0:
            raise ValueError("dataset is empty for this rank")
        my = per_rank[rank if world_size > 1 else 0]
        keep = _subsample_counts(keeps[rank if world_size > 1 else 0], cap)
        n_total = sum(keep)
        self.num_shards = sum(1 for k in keep if k > 0)
        self.source_counts = {}  # rows kept per source dir (this rank)
        for (si, _, _), k in zip(my, keep):
            nm = src_names[src_of[si]]
            self.source_counts[nm] = self.source_counts.get(nm, 0) + k

        store_dev = self.device if self.gpu_resident else torch.device("cpu")
        mk = lambda shape, dt: torch.empty(shape, dtype=dt, device=store_dev)  # noqa: E731
        self.bb = mk((n_total, 12), torch.int64)
        self.meta = mk((n_total, 3), torch.uint8)
        self.move = mk((n_total,), torch.int16)
        self.result = mk((n_total,), torch.int8)
        self.q = mk((n_total,), torch.float16)
        pos = 0
        for (si, a, b), k in zip(my, keep):
            if k <= 0:
                continue
            sel = None
            if k < b - a:
                sel = np.sort(np.random.default_rng([self.seed, si, 17]).choice(b - a, size=k, replace=False))
            with np.load(paths[si]) as z:
                for key in _KEYS:
                    arr = z[key][a:b]
                    arr = arr[sel] if sel is not None else arr
                    dst = getattr(self, key)
                    src = torch.from_numpy(np.ascontiguousarray(arr, dtype=_NP_DT[dst.dtype]))
                    dst[pos:pos + k].copy_(src.to(store_dev) if store_dev.type != "cpu" else src)
            pos += k
        self.n = n_total
        self.nbytes = sum(getattr(self, k).numel() * getattr(self, k).element_size() for k in _KEYS)
        dt = time.time() - t0
        sub = "" if cap >= sizes[rank if world_size > 1 else 0] else f" (subsampled from {sizes[rank if world_size > 1 else 0]:,})"
        log(f"[data] rank {rank}/{world_size}: {n_total:,} positions{sub} from {self.num_shards} shard(s), "
            f"{self.nbytes / 1e9:.2f} GB on {'GPU' if self.gpu_resident and self.device.type != 'cpu' else 'CPU'}, "
            f"loaded in {dt:.1f}s ({self.nbytes / 1e6 / max(dt, 1e-9):.0f} MB/s)")
        if len(src_names) > 1 or any(c is not None for c in src_caps):
            for nm, k in self.source_counts.items():
                log(f"[data]   {k:>13,} ({k / max(n_total, 1):6.1%})  {nm}")

    def __len__(self) -> int:
        return self.n

    # ------------------------------------------------------------------
    def _perm(self, shuffle: bool, store_dev: torch.device) -> torch.Tensor:
        if not shuffle:
            return torch.arange(self.n, device=store_dev)
        g = self._gens.get(store_dev)
        if g is None:
            g = self._gens[store_dev] = torch.Generator(device=store_dev)
        g.manual_seed(self.seed + self.epoch)
        return torch.randperm(self.n, generator=g, device=store_dev)

    @staticmethod
    def _widen(batch: dict) -> dict:
        batch["move"] = batch["move"].long()
        batch["q"] = batch["q"].float()
        return batch

    def _gather(self, idx: torch.Tensor) -> dict:
        return self._widen({k: getattr(self, k).index_select(0, idx) for k in _KEYS})

    def epoch_batches(self, batch_size: int, shuffle: bool = True, drop_last: bool = True,
                      start_batch: int = 0) -> Iterator[dict]:
        nb = self.n // batch_size if drop_last else -(-self.n // batch_size)
        if nb == 0:
            raise ValueError(f"batch_size {batch_size} larger than dataset ({self.n}) with drop_last")
        store_dev = self.device if self.gpu_resident else torch.device("cpu")
        perm = self._perm(shuffle, store_dev)
        # resume: skip by slicing the (deterministic) permutation, never by iterating
        slices = [perm[i * batch_size:(i + 1) * batch_size] for i in range(min(max(start_batch, 0), nb), nb)]
        if self.gpu_resident or self.device.type != "cuda":
            for idx in slices:
                yield self._gather(idx)
            return
        yield from self._prefetched(slices, batch_size)

    def _prefetched(self, slices, batch_size) -> Iterator[dict]:
        """Background thread: gather on CPU into a ring of pinned buffers, copy to GPU on a side stream."""
        depth = max(self.prefetch_depth, 1)
        ring = depth + 2
        bufs = [{k: torch.empty((batch_size,) + getattr(self, k).shape[1:], dtype=getattr(self, k).dtype,
                                pin_memory=True) for k in _KEYS} for _ in range(ring)]
        events = [None] * ring
        q: queue.Queue = queue.Queue(maxsize=depth)
        stop = threading.Event()
        dev = self.device

        def worker():
            try:
                torch.cuda.set_device(dev)
                stream = torch.cuda.Stream(device=dev)
                for i, idx in enumerate(slices):
                    if stop.is_set():
                        return
                    s = i % ring
                    if events[s] is not None:
                        events[s].synchronize()  # previous H2D out of this pinned slot finished
                    buf = bufs[s]
                    n = idx.numel()  # last (partial) batch: use a slice, never resize the pinned buffer
                    for k in _KEYS:
                        torch.index_select(getattr(self, k), 0, idx, out=buf[k][:n])
                    with torch.cuda.stream(stream):
                        gpu = {k: buf[k][:n].to(dev, non_blocking=True) for k in _KEYS}
                        ev = torch.cuda.Event()
                        ev.record(stream)
                    events[s] = ev
                    while not stop.is_set():
                        try:
                            q.put((gpu, ev), timeout=0.5)
                            break
                        except queue.Full:
                            pass
                q.put(None)
            except BaseException as e:  # propagate to consumer
                q.put(e)

        th = threading.Thread(target=worker, daemon=True)
        th.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    return
                if isinstance(item, BaseException):
                    raise item
                gpu, ev = item
                cur = torch.cuda.current_stream(dev)
                cur.wait_event(ev)
                for t in gpu.values():
                    t.record_stream(cur)
                yield self._widen(gpu)  # widening runs on the consumer's stream
        finally:
            stop.set()
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            th.join(timeout=5)

    def infinite_batches(self, batch_size: int) -> Iterator[dict]:
        """Endless shuffled batches. Starts at (self.epoch, self.batch_idx); both advance as batches
        are handed out, so they can be checkpointed and restored for an exact resume."""
        while True:
            for b in self.epoch_batches(batch_size, shuffle=True, drop_last=True, start_batch=self.batch_idx):
                self.batch_idx += 1
                yield b
            self.epoch += 1
            self.batch_idx = 0


def make_targets(batch: dict, result_weight: float, draw_scale: float):
    """Soft WDL targets [B,3] float32 and bool value mask [B] (False => no value label at all)."""
    result, q = batch["result"], batch["q"]
    has_r = result != -128
    has_q = ~torch.isnan(q)
    r = result.to(torch.int64)
    ridx = torch.where(r == 1, 0, torch.where(r == 0, 1, 2))
    t_r = torch.nn.functional.one_hot(ridx, 3).to(torch.float32)
    t_q = wdl_from_q(torch.nan_to_num(q.float(), nan=0.0).clamp(-1, 1), draw_scale)
    both = result_weight * t_r + (1.0 - result_weight) * t_q
    uniform = torch.full_like(t_r, 1.0 / 3.0)
    target = torch.where((has_r & has_q)[:, None], both,
                         torch.where(has_r[:, None], t_r,
                                     torch.where(has_q[:, None], t_q, uniform)))
    return target, has_r | has_q
