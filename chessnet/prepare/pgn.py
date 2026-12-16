"""Lichess PGN (.pgn.zst) -> training shards.  ``python -m chessnet.prepare.pgn --help``."""
from __future__ import annotations

import argparse
import os
import random
import re

import chess
import numpy as np

from chessnet.encoding import _encode_raw, cp_to_q, move_to_index
from chessnet.prepare.common import (Progress, bounded_imap_unordered, empty_arrays,
                                     iter_game_blocks, is_val, log, make_pool)
from chessnet.shards import ShardWriter

_TAG = re.compile(r'\[(\w+) "([^"]*)"\]')
# One pass over movetext: group1 = {comment}, group2 = SAN token. Move numbers, NAGs ($n),
# results (1-0, 0-1, 1/2-1/2, *) and annotation glyphs (?!) are never matched (they don't start with
# a piece/file letter or are excluded from the SAN character class).
_TOKEN = re.compile(r"\{([^}]*)\}|([OKQRBNa-h][^\s{}$?!()]*)")
_EVAL = re.compile(r"\[%eval ([^\]\s]+)\]")
_VARIATION = re.compile(r"\([^()]*\)")
_RESULTS = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}


def _eval_to_q_white(s: str) -> float | None:
    try:
        if s[0] == "#":
            m = int(s[1:])
            return None if m == 0 else (1.0 if m > 0 else -1.0)
        return cp_to_q(float(s) * 100.0)
    except (ValueError, IndexError):
        return None


def _strip_variations(mt: str) -> str:
    while "(" in mt:
        new = _VARIATION.sub(" ", mt)
        if new == mt:
            break
        mt = new
    return mt


def parse_block(args):
    """Worker: raw bytes of many games -> (stats, train_arrays|None, val_arrays|None)."""
    data, p, block_idx = args
    text = data.decode("utf-8", "replace")
    rng = random.Random(p["seed"] * 1_000_003 + block_idx)
    min_elo, min_base, skip_plies = p["min_elo"], p["min_base_time"], p["skip_plies"]
    rate, val_fraction = p["sample_rate"], p["val_fraction"]
    out = {False: ([], [], [], [], []), True: ([], [], [], [], [])}  # masks, meta, move, result, q
    games_seen = games_kept = 0
    for game in re.split(r"(?m)^(?=\[Event )", text):
        if not game.strip():
            continue
        games_seen += 1
        sep = game.find("\n\n")
        if sep < 0:
            continue
        tags = dict(_TAG.findall(game[:sep]))
        # ---- cheap header filter -------------------------------------------------------------
        res = _RESULTS.get(tags.get("Result", "*"))
        if res is None:
            continue
        try:
            if int(tags["WhiteElo"]) < min_elo or int(tags["BlackElo"]) < min_elo:
                continue
            tc = tags["TimeControl"]
            if tc == "-" or int(tc.split("+")[0]) < min_base:
                continue
        except (KeyError, ValueError):
            continue
        if tags.get("Termination") not in ("Normal", "Time forfeit"):
            continue
        if tags.get("Variant", "Standard") != "Standard" or "FEN" in tags:
            continue
        # ---- movetext ------------------------------------------------------------------------
        mt = game[sep + 2:]
        mt = _strip_variations(mt) if "(" in mt else mt
        site = tags.get("Site") or game[:sep]
        dst = out[is_val(site, val_fraction)]
        masks, metas, moves, results, qs = dst
        board = chess.Board()
        ply = 0
        last_white = True
        last_idx = -1   # index into qs of last sampled position (or -1 if not sampled)
        kept_any = False
        for m in _TOKEN.finditer(mt):
            comment = m.group(1)
            if comment is not None:
                if last_idx >= 0 and qs[last_idx] != qs[last_idx]:  # NaN: not yet set
                    em = _EVAL.search(comment)
                    if em:
                        qw = _eval_to_q_white(em.group(1))
                        if qw is not None:
                            qs[last_idx] = qw if last_white else -qw
                last_idx = -1
                continue
            last_idx = -1
            try:
                move = board.parse_san(m.group(2))
            except ValueError:
                break
            if ply >= skip_plies and (rate >= 1.0 or rng.random() < rate):
                try:
                    mi = move_to_index(move, board)
                except ValueError:
                    break
                mk, mm = _encode_raw(board)
                masks.extend(mk)
                metas.append(mm)
                moves.append(mi)
                white = board.turn
                results.append(res if white else -res)
                qs.append(float("nan"))
                last_idx = len(qs) - 1
                last_white = white
                kept_any = True
            board.push(move)
            ply += 1
        games_kept += kept_any
    stats = (games_seen, games_kept)
    arrs = []
    for flag in (False, True):
        masks, metas, moves, results, qs = out[flag]
        n = len(moves)
        if n == 0:
            arrs.append(None)
            continue
        arrs.append((np.array(masks, dtype=np.uint64).reshape(n, 12).view(np.int64),
                     np.array(metas, dtype=np.uint8).reshape(n, 3),
                     np.array(moves, dtype=np.int16), np.array(results, dtype=np.int8),
                     np.array(qs, dtype=np.float16)))
    return stats, arrs[0], arrs[1]


def run(input, out_dir, prefix=None, workers=None, min_elo=2000, min_base_time=180, skip_plies=0,
        sample_rate=1.0, val_fraction=0.01, shard_size=1_000_000, max_games=None, seed=0,
        games_per_block=2000):
    """Convert one PGN(.zst) into <out_dir>/train/*.npz and <out_dir>/val/*.npz. Returns stats dict."""
    workers = workers or os.cpu_count() or 1
    if prefix is None:
        prefix = os.path.basename(str(input)).split(".")[0]
    params = dict(min_elo=min_elo, min_base_time=min_base_time, skip_plies=skip_plies,
                  sample_rate=sample_rate, val_fraction=val_fraction, seed=seed)
    tw = ShardWriter(os.path.join(out_dir, "train"), prefix, shard_size, seed=seed)
    vw = ShardWriter(os.path.join(out_dir, "val"), prefix, shard_size, seed=seed + 1)
    read = {"games": 0}

    def tasks():
        for i, (blk, n) in enumerate(iter_game_blocks(input, games_per_block, max_games)):
            read["games"] += n
            yield (blk, params, i)

    games_seen = games_kept = 0
    prog = Progress(10.0)
    fmt = lambda dt: (f"games read {read['games']:,} seen {games_seen:,} kept {games_kept:,} | "
                      f"train {tw.num_added:,} val {vw.num_added:,} pos | "
                      f"{(tw.num_added + vw.num_added) / max(dt, 1e-9):,.0f} pos/s")
    if workers <= 1:
        results = map(parse_block, tasks())
        pool = None
    else:
        pool = make_pool(workers)
        results = bounded_imap_unordered(pool, parse_block, tasks(), 4 * workers)
    try:
        for (gs, gk), tr, va in results:
            games_seen += gs
            games_kept += gk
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
    return dict(games_read=read["games"], games_seen=games_seen, games_kept=games_kept,
                train_positions=tw.num_added, val_positions=vw.num_added)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default=None)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--min-elo", type=int, default=2000)
    ap.add_argument("--min-base-time", type=int, default=180)
    ap.add_argument("--skip-plies", type=int, default=0)
    ap.add_argument("--sample-rate", type=float, default=1.0)
    ap.add_argument("--val-fraction", type=float, default=0.01)
    ap.add_argument("--shard-size", type=int, default=1_000_000)
    ap.add_argument("--max-games", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--games-per-block", type=int, default=2000)
    a = ap.parse_args(argv)
    st = run(a.input, a.out_dir, a.prefix, a.workers, a.min_elo, a.min_base_time, a.skip_plies,
             a.sample_rate, a.val_fraction, a.shard_size, a.max_games, a.seed, a.games_per_block)
    log(f"done: {st}")
    return st


if __name__ == "__main__":
    main()
