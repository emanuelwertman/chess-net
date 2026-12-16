"""Shared helpers for the prepare pipelines: zstd streaming, block splitting, bounded pools,
deterministic val split, progress logging."""
from __future__ import annotations

import io
import multiprocessing as mp
import re
import sys
import threading
import time
import zlib
from typing import Callable, Iterable, Iterator

import numpy as np

READ_SIZE = 16 << 20  # bytes per decompression read in the main process
_GAME_START = re.compile(rb"^\[Event ", re.M)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def is_val(key: str | bytes, val_fraction: float) -> bool:
    """Deterministic split: crc32(key)/2^32 < val_fraction (1.0 -> always, 0.0 -> never)."""
    if val_fraction <= 0:
        return False
    if isinstance(key, str):
        key = key.encode("utf-8", "replace")
    return (zlib.crc32(key) / 4294967296.0) < val_fraction


def iter_chunks(path: str, read_size: int = READ_SIZE) -> Iterator[bytes]:
    """Yield raw decompressed byte chunks. Truncated/corrupt zstd streams end with a warning
    (everything decoded up to the error is still yielded)."""
    import zstandard

    fh = open(path, "rb")
    try:
        if str(path).endswith(".zst"):
            dctx = zstandard.ZstdDecompressor(max_window_size=2 ** 31)
            dobj = dctx.decompressobj()
            started = False
            try:
                while True:
                    comp = fh.read(min(read_size, 4 << 20))  # bounds the decoded chunk size
                    if not comp:
                        break
                    started = True
                    while comp:
                        out = dobj.decompress(comp)
                        if out:
                            yield out
                        if dobj.eof:  # frame finished; continue with a following frame, if any
                            comp = dobj.unused_data
                            dobj = dctx.decompressobj()
                            started = bool(comp)
                        else:
                            comp = b""
                if started and not dobj.eof:
                    log("WARNING: zstd stream is truncated (incomplete final frame); "
                        "using everything decoded so far")
            except zstandard.ZstdError as e:
                log(f"WARNING: zstd stream ended with error (truncated/corrupt file?): {e}")
        else:
            while True:
                chunk = fh.read(read_size)
                if not chunk:
                    break
                yield chunk
    finally:
        fh.close()


def iter_game_blocks(path: str, games_per_block: int = 2000, max_games: int | None = None,
                     read_size: int = READ_SIZE) -> Iterator[tuple[bytes, int]]:
    """Yield (raw_text_bytes_of_N_games, N). Games start at a line beginning with '[Event '."""
    total = 0
    buf = b""
    done = False
    chunks = iter_chunks(path, read_size)
    while not done:
        chunk = next(chunks, b"")
        eof = not chunk
        buf += chunk
        if eof:
            complete, buf = buf, b""
        else:
            cut = buf.rfind(b"\n[Event ")
            if cut < 0:
                continue
            complete, buf = buf[:cut + 1], buf[cut + 1:]
        starts = [m.start() for m in _GAME_START.finditer(complete)]
        starts.append(len(complete))
        for i in range(0, len(starts) - 1, games_per_block):
            j = min(i + games_per_block, len(starts) - 1)
            n = j - i
            if max_games is not None and total + n >= max_games:
                n = max_games - total
                j = i + n
                done = True
            if n > 0:
                yield complete[starts[i]:starts[j]], n
                total += n
            if done:
                break
        if eof:
            break


def iter_line_blocks(path: str, lines_per_block: int = 20000, max_lines: int | None = None,
                     read_size: int = READ_SIZE) -> Iterator[tuple[bytes, int]]:
    """Yield (bytes containing N complete lines, N)."""
    total = 0
    buf = b""
    done = False
    chunks = iter_chunks(path, read_size)
    while not done:
        chunk = next(chunks, b"")
        eof = not chunk
        buf += chunk
        if eof:
            complete, buf = buf, b""
        else:
            cut = buf.rfind(b"\n")
            if cut < 0:
                continue
            complete, buf = buf[:cut + 1], buf[cut + 1:]
        lines = complete.split(b"\n")
        if lines and lines[-1] == b"":
            lines.pop()
        for i in range(0, len(lines), lines_per_block):
            part = lines[i:i + lines_per_block]
            if max_lines is not None and total + len(part) >= max_lines:
                part = part[:max_lines - total]
                done = True
            if part:
                yield b"\n".join(part), len(part)
                total += len(part)
            if done:
                break
        if eof:
            break


def bounded_imap_unordered(pool, func: Callable, tasks: Iterable, max_in_flight: int):
    """imap_unordered that never has more than ``max_in_flight`` tasks queued/running, so the
    main process doesn't read the whole input into memory."""
    sem = threading.BoundedSemaphore(max_in_flight)

    def gen():
        for t in tasks:
            sem.acquire()
            yield t

    for res in pool.imap_unordered(func, gen(), chunksize=1):
        sem.release()
        yield res


class Progress:
    def __init__(self, interval: float = 10.0):
        self.t0 = time.time()
        self.last = self.t0
        self.interval = interval

    def maybe(self, fmt: Callable[[float], str], force: bool = False) -> None:
        now = time.time()
        if force or now - self.last >= self.interval:
            self.last = now
            log(fmt(now - self.t0))


def make_pool(workers: int):
    ctx = mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")
    return ctx.Pool(workers)


def empty_arrays() -> tuple[np.ndarray, ...]:
    return (np.zeros((0, 12), np.int64), np.zeros((0, 3), np.uint8), np.zeros(0, np.int16),
            np.zeros(0, np.int8), np.zeros(0, np.float16))
