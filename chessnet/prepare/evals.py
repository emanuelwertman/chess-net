"""Lichess eval DB (lichess_db_eval.jsonl.zst) -> shards.  ``python -m chessnet.prepare.evals --help``."""
from __future__ import annotations

import argparse
import os

import chess
import numpy as np

from chessnet.encoding import _encode_raw, cp_to_q, move_to_index
from chessnet.prepare.common import (Progress, bounded_imap_unordered, is_val, iter_line_blocks,
                                     log, make_pool)
from chessnet.shards import ShardWriter

try:  # optional fast JSON
    import orjson
    _loads = orjson.loads
except ImportError:  # pragma: no cover
    import json
    _loads = json.loads


def parse_lines(args):
    """Worker: bytes of N JSONL lines -> (n_lines, n_kept, train_arrays|None, val_arrays|None)."""
    data, p = args
    min_depth, val_fraction = p["min_depth"], p["val_fraction"]
    out = {False: ([], [], [], []), True: ([], [], [], [])}  # masks, meta, move, q
    n_lines = 0
    for line in data.split(b"\n"):
        if not line:
            continue
        n_lines += 1
        try:
            d = _loads(line)
            fen = d["fen"]
            best = None
            for e in d["evals"]:
                if e["depth"] < min_depth:
                    continue
                if best is None or (e["depth"], e.get("knodes", 0)) > (best["depth"], best.get("knodes", 0)):
                    best = e
            if best is None:
                continue
            pv = best["pvs"][0]
            if len(fen.split()) == 4:
                fen += " 0 1"
            board = chess.Board(fen)
            move = board.parse_uci(pv["line"].split()[0])  # raises ValueError if illegal
            if "mate" in pv:
                if pv["mate"] == 0:
                    continue
                qw = 1.0 if pv["mate"] > 0 else -1.0
            else:
                qw = cp_to_q(float(pv["cp"]))
            mi = move_to_index(move, board)
            mk, mm = _encode_raw(board)
        except (KeyError, IndexError, ValueError, TypeError):
            continue
        masks, metas, moves, qs = out[is_val(fen, val_fraction)]
        masks.extend(mk)
        metas.append(mm)
        moves.append(mi)
        qs.append(qw if board.turn == chess.WHITE else -qw)
    arrs = []
    kept = 0
    for flag in (False, True):
        masks, metas, moves, qs = out[flag]
        n = len(moves)
        kept += n
        if n == 0:
            arrs.append(None)
            continue
        arrs.append((np.array(masks, dtype=np.uint64).reshape(n, 12).view(np.int64),
                     np.array(metas, dtype=np.uint8).reshape(n, 3),
                     np.array(moves, dtype=np.int16), np.full(n, -128, np.int8),
                     np.array(qs, dtype=np.float16)))
    return n_lines, kept, arrs[0], arrs[1]


def run(input, out_dir, prefix="evals", workers=None, val_fraction=0.01, shard_size=1_000_000,
        max_lines=None, min_depth=20, seed=0, lines_per_block=20000):
    workers = workers or os.cpu_count() or 1
    params = dict(min_depth=min_depth, val_fraction=val_fraction)
    tw = ShardWriter(os.path.join(out_dir, "train"), prefix, shard_size, seed=seed)
    vw = ShardWriter(os.path.join(out_dir, "val"), prefix, shard_size, seed=seed + 1)
    read = {"lines": 0}

    def tasks():
        for blk, n in iter_line_blocks(input, lines_per_block, max_lines):
            read["lines"] += n
            yield (blk, params)

    lines = kept = 0
    prog = Progress(10.0)
    fmt = lambda dt: (f"lines read {read['lines']:,} parsed {lines:,} kept {kept:,} | "
                      f"train {tw.num_added:,} val {vw.num_added:,} | {kept / max(dt, 1e-9):,.0f} pos/s")
    if workers <= 1:
        pool, results = None, map(parse_lines, tasks())
    else:
        pool = make_pool(workers)
        results = bounded_imap_unordered(pool, parse_lines, tasks(), 4 * workers)
    try:
        for nl, nk, tr, va in results:
            lines += nl
            kept += nk
            if tr is not None:
                tw.add(*tr)
            if va is not None:
                vw.add(*va)
            prog.maybe(fmt)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
        tw.close()
        vw.close()
    prog.maybe(fmt, force=True)
    return dict(lines=read["lines"], kept=kept, train_positions=tw.num_added, val_positions=vw.num_added)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default="evals")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--val-fraction", type=float, default=0.01)
    ap.add_argument("--shard-size", type=int, default=1_000_000)
    ap.add_argument("--max-lines", type=int, default=None)
    ap.add_argument("--min-depth", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lines-per-block", type=int, default=20000)
    a = ap.parse_args(argv)
    st = run(a.input, a.out_dir, a.prefix, a.workers, a.val_fraction, a.shard_size, a.max_lines,
             a.min_depth, a.seed, a.lines_per_block)
    log(f"done: {st}")
    return st


if __name__ == "__main__":
    main()
