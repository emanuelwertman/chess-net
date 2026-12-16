"""Chess.com game-rating estimate by intrinsic performance rating (IPR), calibrated on human games
(DESIGN.md section 10.2).

    python -m chessnet.gamerating collect --pgn A.pgn.zst B.pgn.zst --eval-db lichess_db_eval.jsonl.zst --out-dir D
    python -m chessnet.gamerating botmoves --joined D/joined.jsonl.zst --model export.pt --nodes 0 50 200 800 --out-dir D
    python -m chessnet.gamerating fit --joined D/joined.jsonl.zst --bot D/botmoves_*.json --elo-json models/elo.json

Human positions come from rated Lichess blitz/rapid games and are judged by the Stockfish multi-PV lines of
the Lichess eval DB. For every move we compute the win-probability loss against the best line. Mean loss falls
log-linearly with the mover's rating; the bot's moves on the same positions are placed on that human curve,
converted to chess.com with the ChessGoals Lichess -> chess.com comparison. A statistical estimate, not an
official rating (caveats in DESIGN.md).
"""
from __future__ import annotations

import argparse
import bisect
import collections
import datetime
import glob
import json
import math
import multiprocessing as mp
import os
import random
import re
import sys
import time
import zlib
from pathlib import Path

import chess
import numpy as np

from .prepare.common import (Progress, bounded_imap_unordered, iter_chunks, iter_game_blocks, log,
                             make_pool)
from .prepare.pgn import _TOKEN, _strip_variations

try:  # optional fast JSON, as in prepare/evals.py
    import orjson
    _loads = orjson.loads
except ImportError:  # pragma: no cover
    _loads = json.loads

METHOD = "ipr-lichess-evaldb"
CLASSES = ("blitz", "rapid")
BIN_LO, BIN_HI, BIN_W = 600, 3000, 100     # mover-rating bins [600,700) ... [2900,3000)
MIN_PLY = 16                               # first candidate ply (0-based index of the move to be played)
MIN_GAME_PLIES = 30
MIN_PVS, MIN_DEPTH = 3, 18
CP_MAX_ABS = 300                           # positions already decided are excluded
CP_CLIP = 1500
WIN_K = 0.00368208                         # Lichess win-probability slope
COV_MIN = 0.5                              # per-game coverage for the "analysed whole game" variant
EVAL_DB_LINES = 418_731_891
# measured on 20k random positions per rating bin (scripts/coverage_probe.py, 2026-11): eval-DB hit rate
COVERAGE_PRIOR = ((600, .013), (800, .012), (1000, .020), (1200, .026), (1400, .031), (1600, .042),
                  (1800, .056), (2000, .074), (2200, .091), (2400, .105))

# ChessGoals rating comparison (chessgoals.com/rating-comparison, updated July 2026, ~20,000 active players).
# A statistical correspondence between the pools, not a rule.
# Columns: chesscom_blitz, lichess_blitz, lichess_rapid, chesscom_rapid.
CHESSGOALS_SOURCE = "chessgoals.com/rating-comparison (updated 2026-07, ~20,000 active players)"
CHESSGOALS = (
    (500, 1090, 1290, 815), (600, 1160, 1360, 905), (700, 1225, 1425, 995), (800, 1290, 1490, 1085),
    (900, 1360, 1555, 1170), (1000, 1425, 1615, 1255), (1100, 1490, 1680, 1340), (1150, 1525, 1710, 1380),
    (1200, 1555, 1740, 1420), (1250, 1590, 1765, 1460), (1300, 1620, 1795, 1500), (1350, 1655, 1825, 1540),
    (1400, 1685, 1850, 1580), (1450, 1720, 1880, 1620), (1500, 1755, 1905, 1655), (1550, 1785, 1935, 1690),
    (1600, 1820, 1960, 1730), (1650, 1850, 1990, 1765), (1700, 1885, 2015, 1800), (1750, 1915, 2040, 1835),
    (1800, 1950, 2065, 1870), (1850, 1980, 2090, 1900), (1900, 2015, 2115, 1935), (1950, 2045, 2140, 1965),
    (2000, 2080, 2165, 1995), (2100, 2145, 2215, 2055), (2200, 2210, 2260, 2110), (2300, 2275, 2310, 2165),
    (2400, 2340, 2355, 2215), (2500, 2410, 2400, 2260), (2600, 2475, 2445, 2300), (2700, 2540, 2490, 2340),
    (2800, 2610, 2530, 2375), (2900, 2675, 2575, 2405), (3000, 2745, 2615, 2430))
# class -> (lichess column, chess.com column) of CHESSGOALS
_COLS = {"blitz": (1, 0), "rapid": (2, 3)}


# ---------------------------------------------------------------------------
# rating conversion
# ---------------------------------------------------------------------------
def lichess_to_chesscom(rating: float, cls: str) -> tuple[float, bool]:
    """Piecewise-linear Lichess -> chess.com mapping for ``cls`` ("blitz"|"rapid"). Outside the table rating
    differences carry over 1:1 from the end row (both sites use Glicko: equal gaps mean equal odds); extending the
    end segments' slopes instead (1.43 for blitz) turned a 3360 Lichess blitz estimate into 3880 chess.com.
    Returns (rating, extrapolated)."""
    ci, cj = _COLS[cls]
    xs = [row[ci] for row in CHESSGOALS]
    ys = [row[cj] for row in CHESSGOALS]
    if rating < xs[0]:
        return ys[0] + (rating - xs[0]), True
    if rating > xs[-1]:
        return ys[-1] + (rating - xs[-1]), True
    i = min(max(bisect.bisect_right(xs, rating) - 1, 0), len(xs) - 2)
    slope = (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i])
    return ys[i] + slope * (rating - xs[i]), False


# ---------------------------------------------------------------------------
# small io helpers
# ---------------------------------------------------------------------------
def _month(path) -> str:
    m = re.search(r"(\d{4}-\d{2})", os.path.basename(str(path)))
    return m.group(1) if m else re.sub(r"\W", "_", os.path.basename(str(path)).split(".")[0])


def _write_json(path, d):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f)
    os.replace(tmp, path)


def _read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


class JsonlWriter:
    """jsonl (optionally .zst) writer; the file appears under its final name only after close()."""

    def __init__(self, path):
        import zstandard

        self.path, self.tmp = str(path), f"{path}.tmp{os.getpid()}"
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.tmp, "wb")
        self.w = zstandard.ZstdCompressor(level=3).stream_writer(self.fh) if self.path.endswith(".zst") else self.fh

    def write(self, b: bytes):
        self.w.write(b)

    def abort(self):
        try:
            self.fh.close()
            os.remove(self.tmp)
        except OSError:
            pass

    def close(self):
        if self.w is not self.fh:
            self.w.close()
        self.fh.close()
        os.replace(self.tmp, self.path)


def iter_jsonl(path):
    """Yield parsed objects of a jsonl[.zst] file."""
    rest = b""
    for chunk in iter_chunks(str(path)):
        lines = (rest + chunk).split(b"\n")
        rest = lines.pop()
        for ln in lines:
            if ln:
                yield _loads(ln)
    if rest.strip():
        yield _loads(rest)


def rating_bin(r: int) -> int | None:
    return r // BIN_W * BIN_W if BIN_LO <= r < BIN_HI else None


def cell_name(cls: str, b: int) -> str:
    return f"{cls}:{b}"


def coverage_prior(b: int) -> float:
    xs = [x for x, _ in COVERAGE_PRIOR]
    ys = [y for _, y in COVERAGE_PRIOR]
    return float(np.interp(b + BIN_W / 2, xs, ys))


# ---------------------------------------------------------------------------
# PGN parsing (workers)
# ---------------------------------------------------------------------------
_EVENT = re.compile(r'\[Event "Rated (Blitz|Rapid)')
_WELO = re.compile(r'\[WhiteElo "(\d+)"\]')
_BELO = re.compile(r'\[BlackElo "(\d+)"\]')
_SITE = re.compile(r'\[Site "[^"]*?([A-Za-z0-9]+)"\]')
_LASTNUM = re.compile(r"\s(\d+)(\.{1,3})\s")
_SPLIT = re.compile(r"(?m)^(?=\[Event )")


def _header(game: str):
    """Cheap header filter: (cls, white_elo, black_elo, game_id, movetext_start) or None."""
    m = _EVENT.match(game)
    if not m:
        return None
    sep = game.find("\n\n")
    if sep < 0:
        return None
    head = game[:sep]
    mw, mb = _WELO.search(head), _BELO.search(head)
    if not (mw and mb) or '[FEN "' in head:
        return None
    if 'Title "BOT"]' in head:  # engine accounts play rated games too (36% of games with a 2800+ player)
        return None
    ms = _SITE.search(head)
    return m.group(1).lower(), int(mw.group(1)), int(mb.group(1)), (ms.group(1) if ms else ""), sep + 2


def _games(data: bytes):
    for game in _SPLIT.split(data.decode("utf-8", "replace")):
        if game.strip():
            yield game


def _sides(cls, we, be):
    """(is_white, rating, cell) for each side whose rating falls into a bin."""
    for white, r in ((True, we), (False, be)):
        b = rating_bin(r)
        if b is not None:
            yield white, r, cell_name(cls, b)


def count_block(args):
    """Worker (plan pass): per cell, number of (game, side) pairs and an estimate of their positions."""
    data = args[0]
    cells: dict = collections.defaultdict(lambda: [0, 0])
    games = 0
    for game in _games(data):
        h = _header(game)
        if h is None:
            continue
        cls, we, be, _gid, start = h
        tail = _LASTNUM.findall(game[-300:])
        if not tail:
            continue
        num, dots = int(tail[-1][0]), tail[-1][1]
        plies = 2 * num if dots == "..." else 2 * num - 1   # estimate from the last move number
        if plies < MIN_GAME_PLIES:
            continue
        games += 1
        for white, _r, cell in _sides(cls, we, be):
            c = cells[cell]
            c[0] += 1
            c[1] += (plies - MIN_PLY + (1 if white else 0)) // 2
    return games, dict(cells)


def collect_block(args):
    """Worker (candidate pass): games -> (jsonl bytes, {cell: [games, candidates]}).

    ``policy[cell] = (keep_prob, full_prob)``: a (game, side) is kept with keep_prob; a kept side takes all
    its plies >= 16 with full_prob, else ``params["k"]`` random ones."""
    data, policy, params, block_idx = args
    rng = random.Random(params["seed"] * 1_000_003 + block_idx)
    k_sampled = params["k"]
    lines, stats = [], collections.defaultdict(lambda: [0, 0])
    for game in _games(data):
        h = _header(game)
        if h is None or policy is None:
            continue
        cls, we, be, gid, start = h
        sides = [(white, r, cell) for white, r, cell in _sides(cls, we, be) if cell in policy]
        if not sides:
            continue
        mt = game[start:]
        if "(" in mt:
            mt = _strip_variations(mt)
        toks = [m.group(2) for m in _TOKEN.finditer(mt) if m.group(2)]
        n = len(toks)
        if n < MIN_GAME_PLIES:
            continue
        chosen: dict[int, str] = {}   # ply -> cell
        all_full = True
        for white, _r, cell in sides:
            q, pf = policy[cell]
            if rng.random() >= q:
                continue
            avail = list(range(MIN_PLY + (0 if white else 1), n, 2))
            if rng.random() < pf:
                pl = avail
            else:
                pl = rng.sample(avail, min(k_sampled, len(avail)))
                all_full = all_full and len(pl) == len(avail)
            for p in pl:
                chosen[p] = cell
        if not chosen:
            continue
        board = chess.Board()
        ucis, keys = [], {}
        last = max(chosen)
        for i in range(last + 1):
            try:
                mv = board.parse_san(toks[i])
            except ValueError:
                break
            if i in chosen:
                keys[i] = board.epd()
            ucis.append(mv.uci())
            board.push(mv)
        plies = sorted(keys)
        if len(plies) != len(chosen):
            all_full = False
        if not plies:
            continue
        for p in plies:
            s = stats[chosen[p]]
            s[1] += 1
        for cell in {chosen[p] for p in plies}:
            stats[cell][0] += 1
        rec = {"g": gid, "c": cls, "wr": we, "br": be, "mv": " ".join(ucis), "p": plies,
               "k": [keys[p] for p in plies], "full": int(all_full)}
        lines.append(json.dumps(rec, separators=(",", ":")))
    blob = ("\n".join(lines) + "\n").encode() if lines else b""
    return blob, dict(stats)


# ---------------------------------------------------------------------------
# collect: plan -> candidates -> eval-DB join
# ---------------------------------------------------------------------------
def _run_blocks(path, func, mk_task, workers, games_per_block, max_games, on_result, fmt):
    read = {"games": 0}

    def tasks():
        for i, (blk, n) in enumerate(iter_game_blocks(str(path), games_per_block, max_games)):
            read["games"] += n
            yield mk_task(blk, i)

    prog = Progress(10.0)
    fm = lambda dt: f"{_month(path)} games read {read['games']:,} ({read['games'] / max(dt, 1e-9):,.0f}/s) | {fmt()}"
    if workers <= 1:
        pool, results = None, map(func, tasks())
    else:
        pool = make_pool(workers)
        results = bounded_imap_unordered(pool, func, tasks(), 4 * workers)
    try:
        for r in results:
            on_result(r)
            prog.maybe(fm)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    prog.maybe(fm, force=True)
    return read["games"]


def run_plan(path, workers=None, games_per_block=5000, max_games=None) -> dict:
    """Pass 1: how many (game, side) pairs and positions exist per (class, rating bin) in this month."""
    cells: dict = collections.defaultdict(lambda: [0, 0])
    tot = {"kept": 0}

    def add(r):
        g, c = r
        tot["kept"] += g
        for k, (n, p) in c.items():
            cells[k][0] += n
            cells[k][1] += p

    games_read = _run_blocks(path, count_block, lambda b, i: (b,), workers or os.cpu_count() or 1,
                             games_per_block, max_games, add, lambda: f"eligible games {tot['kept']:,}")
    return {"games_read": games_read, "games_eligible": tot["kept"], "cells": dict(cells)}


def make_policy(plans: list[dict], target_joined=600, margin=3.0, p_full=0.3, k=4,
                max_candidates=15_000_000, avail_cap=None) -> dict:
    """Per-cell sampling policy from the plan counts. Cell target = target_joined * margin / coverage(bin)
    candidates; scarce cells keep every game and every ply, common ones a random subset of games, of which a
    fraction ``p_full`` contributes all plies (so that per-game coverage is measurable) and the rest ``k`` plies."""
    tot: dict = collections.defaultdict(lambda: [0, 0])
    for pl in plans:
        for c, (g, p) in pl["cells"].items():
            tot[c][0] += g
            tot[c][1] += p
    targets = {c: target_joined * margin / coverage_prior(int(c.split(":")[1])) for c in tot}
    scale = min(1.0, max_candidates / max(sum(min(targets[c], tot[c][1]) for c in tot), 1))
    policy, info = {}, {}
    for c, (g, p) in sorted(tot.items()):
        if g == 0:
            continue
        t = min(targets[c], p) * scale
        a = p / g                                    # mean positions of a side of a game
        if p <= t or a <= k:
            q, pf = 1.0, 1.0
        elif t / g >= p_full * a + (1 - p_full) * k:   # fewer games than needed: keep all, more full games
            q, pf = 1.0, min(1.0, max(p_full, (t / g - k) / (a - k)))
        else:
            q, pf = t / (g * (p_full * a + (1 - p_full) * k)), p_full
        policy[c] = (q, pf)
        info[c] = {"games": g, "positions": p, "target": round(t), "keep": round(q, 5), "full": round(pf, 4)}
    return {"policy": policy, "info": info}


def run_parse(path, out_path, policy, workers=None, seed=0, k=4, games_per_block=5000, max_games=None,
              total_games=None) -> dict:
    """Pass 2: write candidate games (jsonl.zst). Returns {cell: [games, candidates]} and totals."""
    params = {"seed": seed, "k": k}
    w = JsonlWriter(out_path)
    stats: dict = collections.defaultdict(lambda: [0, 0])
    t0 = time.time()
    read = {"n": 0}

    def add(r):
        blob, st = r
        if blob:
            w.write(blob)
        for c, (g, n) in st.items():
            stats[c][0] += g
            stats[c][1] += n

    def fmt():
        cand = sum(v[1] for v in stats.values())
        eta = ""
        if total_games and read["n"]:
            eta = f" ETA {(time.time() - t0) * (total_games / max(read['n'], 1) - 1):,.0f}s"
        return f"candidates {cand:,}{eta}"

    try:
        games_read = _run_blocks(path, collect_block, lambda b, i: (b, policy, params, i),
                                 workers or os.cpu_count() or 1, games_per_block, max_games, add, fmt)
    except BaseException:
        w.abort()
        raise
    w.close()
    return {"games_read": games_read, "cells": dict(stats)}


def scan_eval(path, keys: dict, min_pvs=MIN_PVS, min_depth=MIN_DEPTH, total_lines=EVAL_DB_LINES,
              max_lines=None) -> tuple[dict, dict]:
    """Stream the eval DB once. ``keys`` maps FEN key (bytes) -> id. JSON is parsed only for matching lines.
    Per hit the eval entry with the most PVs (ties: greater depth) is kept, then the PV/depth filters apply.
    Returns ({id: (depth, [[uci, cp, mate], ...])}, stats)."""
    hits: dict = {}
    seen: set = set()
    n = 0
    t0 = time.time()
    prog = Progress(15.0)
    rest = b""
    fmt = lambda dt: (f"eval lines {n:,} / {total_lines:,} ({n / max(dt, 1e-9) / 1e6:.2f}M/s) hits {len(seen):,} "
                      f"kept {len(hits):,} ETA {dt * (total_lines / max(n, 1) - 1):,.0f}s")
    first = True
    for chunk in iter_chunks(str(path)):
        lines = (rest + chunk).split(b"\n")
        rest = lines.pop()
        if first and lines:
            first = False
            if not lines[0].startswith(b'{"fen":"'):
                raise ValueError("unexpected eval DB line format: " + lines[0][:80].decode("utf-8", "replace"))
        for line in lines:
            key = line[8:line.find(b'"', 8)]
            i = keys.get(key)
            if i is None:
                continue
            seen.add(i)
            try:
                best = None
                for e in _loads(line)["evals"]:
                    pvs = e["pvs"]
                    cand = (len(pvs), e["depth"])
                    if best is None or cand > best[0]:
                        best = (cand, pvs)
                if best is None or best[0][0] < min_pvs or best[0][1] < min_depth:
                    continue
                old = hits.get(i)
                pv = [[p["line"].split(" ", 1)[0], p.get("cp"), p.get("mate")] for p in best[1]]
                if old is None or (len(pv), best[0][1]) > (len(old[1]), old[0]):
                    hits[i] = (best[0][1], pv)
            except (KeyError, TypeError, ValueError, IndexError):
                continue
        n += len(lines)
        prog.maybe(fmt)
        if max_lines and n >= max_lines:
            break
    prog.maybe(fmt, force=True)
    return hits, {"lines": n, "matched": len(seen), "kept": len(hits), "seconds": time.time() - t0}


def run_join(cand_paths, eval_path, out_path, total_lines=EVAL_DB_LINES, max_lines=None,
             max_candidates=15_000_000) -> dict:
    """Join candidate files with the eval DB; write the positions file (jsonl.zst)."""
    keys: dict = {}
    ncand = ngames = 0
    for p in cand_paths:
        for rec in iter_jsonl(p):
            ngames += 1
            for k in rec["k"]:
                ncand += 1
                kb = k.encode()
                if kb not in keys:
                    keys[kb] = len(keys)
            if ncand > max_candidates:
                raise MemoryError(f"more than {max_candidates:,} candidate positions")
    log(f"{ngames:,} candidate games, {ncand:,} candidates, {len(keys):,} distinct FEN keys")
    hits, st = scan_eval(eval_path, keys, total_lines=total_lines, max_lines=max_lines)
    out = JsonlWriter(out_path)
    npos = 0
    per_cell: dict = collections.defaultdict(lambda: [0, 0])   # cell -> [candidates, joined]
    for p in cand_paths:
        for rec in iter_jsonl(p):
            ucis = rec["mv"].split(" ")
            found = [hits.get(keys[k.encode()]) for k in rec["k"]]
            nj = sum(f is not None for f in found)
            cov = round(nj / len(found), 4) if rec["full"] else None
            for ply, k, f in zip(rec["p"], rec["k"], found):
                r = rec["wr"] if ply % 2 == 0 else rec["br"]
                cell = per_cell[cell_name(rec["c"], rating_bin(r))]
                cell[0] += 1
                if f is None:
                    continue
                cell[1] += 1
                out.write(json.dumps({"id": npos, "g": rec["g"], "c": rec["c"], "ply": ply, "r": r, "f": k,
                                      "mv": " ".join(ucis[:ply]), "h": ucis[ply], "cov": cov, "d": f[0],
                                      "pv": f[1]}, separators=(",", ":")).encode() + b"\n")
                npos += 1
    out.close()
    meta = {"games": ngames, "candidates": ncand, "distinct_keys": len(keys), "positions": npos,
            "eval_scan": st, "cells": dict(per_cell), "date": datetime.date.today().isoformat()}
    _write_json(str(out_path) + ".meta.json", meta)
    return meta


def _plan_job(path, out, workers, games_per_block, max_games):
    _write_json(out, run_plan(path, workers, games_per_block, max_games))


def _parse_job(path, out, policy, workers, seed, k, games_per_block, max_games, total_games, stats_out):
    _write_json(stats_out, run_parse(path, out, policy, workers, seed, k, games_per_block, max_games, total_games))


def _in_processes(jobs, workers):
    """Run (func, args) jobs, one process per month, sharing the workers (the PGN reader of a month is a single
    core and the bottleneck, so months go in parallel). A single job runs inline."""
    if not jobs:
        return
    per = max(1, workers // len(jobs))
    jobs = [(f, a[:2] + (per,) + a[3:] if f is _plan_job else a[:3] + (per,) + a[4:]) for f, a in jobs]
    if len(jobs) == 1:
        jobs[0][0](*jobs[0][1])
        return
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=f, args=a) for f, a in jobs]
    for pr in procs:
        pr.start()
    for pr in procs:
        pr.join()
    if any(pr.exitcode != 0 for pr in procs):
        raise RuntimeError(f"a month job failed: exit codes {[pr.exitcode for pr in procs]}")


def run_collect(pgns, eval_db, out_dir, steps=("plan", "parse", "join"), workers=None, seed=0, target_joined=600,
                margin=3.0, p_full=0.3, k=4, max_candidates=15_000_000, games_per_block=5000, max_games=None,
                eval_lines=EVAL_DB_LINES, max_eval_lines=None, force=False) -> dict:
    """Resumable: every month's plan and candidate file, and the joined file, are skipped when present."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    months = [(_month(p), p) for p in pgns]
    workers = workers or os.cpu_count() or 1
    plans = []
    if "plan" in steps or "parse" in steps:
        todo = [(m, p) for m, p in months if force or _read_json(out_dir / f"plan_{m}.json") is None]
        _in_processes([(_plan_job, (p, out_dir / f"plan_{m}.json", workers, games_per_block, max_games))
                       for m, p in todo], workers)
        plans = [_read_json(out_dir / f"plan_{m}.json") for m, _ in months]
        pol = make_policy(plans, target_joined, margin, p_full, k, max_candidates)
        _write_json(out_dir / "policy.json", pol["info"])
        for c, v in pol["info"].items():
            log(f"  {c:12s} games {v['games']:>10,} positions {v['positions']:>12,} target {v['target']:>8,} "
                f"keep {v['keep']:.4f} full {v['full']:.2f}")
    cand_paths = [out_dir / f"candidates_{m}.jsonl.zst" for m, _ in months]
    if "parse" in steps:
        todo = [(m, p, cp, pl) for (m, p), cp, pl in zip(months, cand_paths, plans) if force or not cp.exists()]
        _in_processes([(_parse_job, (p, cp, pol["policy"], workers, seed + zlib.crc32(m.encode()) % 1000, k,
                                     games_per_block, max_games, pl["games_read"], out_dir / f"candidates_{m}.stats.json"))
                       for m, p, cp, pl in todo], workers)
    meta = None
    joined = out_dir / "joined.jsonl.zst"
    if "join" in steps:
        if joined.exists() and not force:
            log("joined file exists, skipping (use --force)")
        else:
            meta = run_join(cand_paths, eval_db, joined, eval_lines, max_eval_lines, max_candidates)
            log(f"joined {meta['positions']:,} positions of {meta['candidates']:,} candidates")
    return meta or {}


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def win_prob(cp: float) -> float:
    cp = max(-CP_CLIP, min(CP_CLIP, cp))
    return 1.0 / (1.0 + math.exp(-WIN_K * cp))


def detect_pov(rows, min_rows=50) -> str:
    """Are eval-DB scores side-to-move ("stm") or White's ("white") view? In stm view the first PV is never
    worse than the last, for either colour; in White's view that fails for Black to move."""
    n = good = 0
    for r in rows:
        pv = r["pv"]
        if len(pv) < 2 or r["f"].split(" ")[1] != "b" or pv[0][1] is None or pv[-1][1] is None:
            continue
        n += 1
        good += pv[0][1] >= pv[-1][1]
        if n >= 20000:
            break
    if n < min_rows:
        return "white"   # same convention as prepare/evals.py
    return "stm" if good / n > 0.5 else "white"


def prepare_rows(rows, pov="stm") -> list[dict]:
    """Add ``pw`` (list of (uci, W) in the mover's view, PV order) and ``bin`` to every usable position;
    positions with ply < 16, a mate score or |cp| > 300 at PV1 are dropped."""
    out = []
    for r in rows:
        if r["ply"] < MIN_PLY or not r["pv"]:
            continue
        flip = pov == "white" and r["f"].split(" ")[1] == "b"
        pw = []
        bad = False
        cp1 = None
        for i, (u, cp, mate) in enumerate(r["pv"]):
            if mate is not None:
                if i == 0:
                    bad = True
                    break
                pw.append((u, 1.0 if (-mate if flip else mate) > 0 else 0.0))
            elif cp is None:
                bad = True
                break
            else:
                c = -cp if flip else cp
                if i == 0:
                    cp1 = c
                pw.append((u, win_prob(c)))
        if bad or cp1 is None or abs(cp1) > CP_MAX_ABS:
            continue
        b = rating_bin(r["r"])
        if b is None:
            continue
        d = dict(r)
        d["pw"], d["bin"] = pw, b
        out.append(d)
    return out


def move_metrics(pw, move: str) -> tuple[float, int, bool]:
    """(loss, T1, censored). A move outside the listed PVs is scored as the worst listed line (censored)."""
    best = pw[0][1]
    for u, w in pw:
        if u == move:
            return max(0.0, best - w), int(u == pw[0][0]), False
    return max(0.0, best - min(w for _, w in pw)), 0, True


# ---------------------------------------------------------------------------
# paired fit
# ---------------------------------------------------------------------------
def _g(metric: str, y: np.ndarray) -> float:
    """Link of the mean: log(loss) or logit(T1)."""
    m = float(np.mean(y))
    if metric == "loss":
        return math.log(m) if m > 0 else float("nan")
    return math.log(m / (1 - m)) if 0 < m < 1 else float("nan")


def wls(x, y, w) -> tuple[float, float, float]:
    """Weighted least squares y = a + s x. Returns (s, a, R^2)."""
    x, y, w = (np.asarray(v, float) for v in (x, y, w))
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    sxx = float(np.sum(w * (x - xm) ** 2))
    s = float(np.sum(w * (x - xm) * (y - ym)) / sxx) if sxx > 0 else 0.0
    a = ym - s * xm
    sst = float(np.sum(w * (y - ym) ** 2))
    r2 = 1 - float(np.sum(w * (y - (a + s * x)) ** 2)) / sst if sst > 0 else 0.0
    return s, float(a), r2


def paired_fit(rows, bot: dict, metric="loss", min_bin=100, n_boot=200, seed=0) -> dict | None:
    """Human curve g(mean metric) = a + s * rating over 100-point bins (all ``rows``), bot placed on it using the
    same positions (``bot``: id -> UCI move). Returns the combined estimate (inverse-variance over bins) with a
    bootstrap interval, or None if the fit is impossible. Ratings are Lichess mover ratings."""
    n = len(rows)
    X = np.array([r["r"] for r in rows], float)
    H = np.empty(n)
    B = np.full(n, np.nan)
    for i, r in enumerate(rows):
        loss, t1, _ = move_metrics(r["pw"], r["h"])
        H[i] = loss if metric == "loss" else t1
        m = bot.get(r["id"])
        if m is not None:
            loss, t1, _ = move_metrics(r["pw"], m)
            B[i] = loss if metric == "loss" else t1
    curve, pair = collections.defaultdict(list), collections.defaultdict(list)
    for i, r in enumerate(rows):
        curve[r["bin"]].append(i)
        if not math.isnan(B[i]):
            pair[r["bin"]].append(i)
    curve = {b: np.array(v) for b, v in curve.items() if len(v) >= min_bin}
    pair = {b: np.array(v) for b, v in pair.items() if len(v) >= min_bin}

    def solve(cidx, pidx):
        xs, ys, ws = [], [], []
        for b, idx in cidx.items():
            g = _g(metric, H[idx])
            if not math.isnan(g):
                xs.append(X[idx].mean()), ys.append(g), ws.append(len(idx))
        if len(xs) < 3:
            return None
        s, a, r2 = wls(xs, ys, ws)
        if s == 0:
            return None
        est = {}
        for b, idx in pidx.items():
            gh, gb = _g(metric, H[idx]), _g(metric, B[idx])
            if not (math.isnan(gh) or math.isnan(gb)):
                est[b] = float(X[idx].mean() + (gb - gh) / s)
        return s, a, r2, est

    base = solve(curve, pair)
    if base is None or not base[3]:
        return None
    s, a, r2, est = base
    rng = np.random.default_rng(seed)
    rs = lambda d: {b: idx[rng.integers(0, len(idx), len(idx))] for b, idx in d.items()}
    boots = []
    for _ in range(n_boot):
        r_ = solve(rs(curve), rs(pair))
        if r_ is not None:
            boots.append(r_[3])
    bins = sorted(est)
    arr = np.array([[bt.get(b, np.nan) for b in bins] for bt in boots]) if boots else np.zeros((0, len(bins)))
    se = np.nanstd(arr, axis=0, ddof=1) if len(arr) > 2 else np.full(len(bins), np.nan)
    ok = np.isfinite(se) & (se > 0)
    if not ok.any():   # no usable variances: plain mean
        w = np.ones(len(bins))
    else:
        w = np.where(ok, 1 / np.where(ok, se, 1) ** 2, 0.0)
    e = np.array([est[b] for b in bins])
    combined = float(np.sum(w * e) / np.sum(w))
    if len(arr) > 2:
        wm = np.where(np.isfinite(arr), w, 0.0)
        reps = np.sum(wm * np.nan_to_num(arr), axis=1) / np.maximum(wm.sum(axis=1), 1e-12)
        ci = [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]
    else:
        ci = [combined, combined]
    table = []
    for j, b in enumerate(bins):
        idx = pair[b]
        table.append({"bin": b, "n": len(idx), "rating": float(X[idx].mean()), "human": float(H[idx].mean()),
                      "bot": float(B[idx].mean()), "est": est[b], "se": None if not np.isfinite(se[j]) else float(se[j]),
                      "weight": float(w[j] / w.sum())})
    return {"metric": metric, "est": combined, "ci": ci, "s": s, "a": a, "r2": r2, "bins": table,
            "positions": int(sum(len(v) for v in pair.values())), "n_boot": len(boots)}


def human_table(rows) -> list[dict]:
    """Per bin: positions, mean rating, mean loss, T1 rate, censored share (humans only)."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["bin"]].append(move_metrics(r["pw"], r["h"]) + (r["r"],))
    out = []
    for b in sorted(by):
        v = np.array(by[b], float)
        out.append({"bin": b, "n": len(v), "rating": float(v[:, 3].mean()), "loss": float(v[:, 0].mean()),
                    "t1": float(v[:, 1].mean()), "censored": float(v[:, 2].mean())})
    return out


def human_curve(table, metric="loss", min_bin=100) -> dict | None:
    pts = [t for t in table if t["n"] >= min_bin and 0 < t["loss" if metric == "loss" else "t1"] < (1e9 if metric == "loss" else 1)]
    if len(pts) < 3:
        return None
    y = [math.log(t["loss"]) if metric == "loss" else math.log(t["t1"] / (1 - t["t1"])) for t in pts]
    s, a, r2 = wls([t["rating"] for t in pts], y, [t["n"] for t in pts])
    return {"s": s, "a": a, "r2": r2, "bins": len(pts)}


def analyze(rows, bot_by_nodes: dict, cls: str, min_bin=100, n_boot=200, seed=0) -> dict:
    """All variants/metrics for one time class. ``rows`` are prepared rows of that class."""
    res = {"human": {}, "nodes": {}}
    variants = {"all": rows, f"coverage>={COV_MIN}": [r for r in rows if r["cov"] is not None and r["cov"] >= COV_MIN]}
    for name, vr in variants.items():
        res["human"][name] = {"table": human_table(vr), "positions": len(vr)}
        for metric in ("loss", "t1"):
            res["human"][name][metric] = human_curve(res["human"][name]["table"], metric, min_bin)
    for nodes, bot in bot_by_nodes.items():
        out = {}
        for name, vr in variants.items():
            paired = [r for r in vr if r["id"] in bot]
            per_bin = collections.Counter(r["bin"] for r in paired)
            out[name] = {"loss": paired_fit(vr, bot, "loss", min_bin, n_boot, seed),
                         "t1": paired_fit(vr, bot, "t1", min_bin, n_boot, seed),
                         "paired": len(paired), "bins_ge_200": sum(v >= 200 for v in per_bin.values())}
        cov_name = f"coverage>={COV_MIN}"
        use_cov = out[cov_name]["bins_ge_200"] >= 8 and out[cov_name]["loss"] is not None
        out["primary"] = cov_name if use_cov else "all"
        res["nodes"][nodes] = out
    return res


# ---------------------------------------------------------------------------
# bot moves
# ---------------------------------------------------------------------------
def select_sample(rows, n_per_bin=400, n_cov_per_bin=250, seed=0) -> list[dict]:
    """Seeded subsample per (class, bin): n_per_bin uniformly from the eligible positions plus, if needed,
    more from the coverage>=0.5 ones so that the coverage-filtered variant also has n_cov_per_bin."""
    cells = collections.defaultdict(list)
    for r in rows:
        cells[(r["c"], r["bin"])].append(r)
    chosen = []
    for key in sorted(cells):
        rs = sorted(cells[key], key=lambda r: r["id"])
        random.Random(f"{seed}:{key}").shuffle(rs)
        pick, rest = rs[:n_per_bin], rs[n_per_bin:]
        have = sum(r["cov"] is not None and r["cov"] >= COV_MIN for r in pick)
        extra = [r for r in rest if r["cov"] is not None and r["cov"] >= COV_MIN][:max(0, n_cov_per_bin - have)]
        chosen += pick + extra
    random.Random(seed).shuffle(chosen)   # partial runs stay balanced
    return chosen


def rebuild_board(r: dict):
    board = chess.Board()
    for u in (r["mv"].split(" ") if r["mv"] else []):
        board.push_uci(u)
    return board


def bot_path(out_dir, key, nodes, shard=(0, 1)) -> Path:
    """One file per (model, nodes[, shard]), so jobs for different node counts / shards can run in parallel."""
    tail = f"_s{shard[0]}of{shard[1]}" if shard[1] > 1 else ""
    return Path(out_dir) / ("botmoves_" + re.sub(r"[^\w.-]+", "_", key) + f"_n{int(nodes)}{tail}.json")


def run_botmoves(joined, models, nodes_list, out_dir, n_per_bin=400, n_cov_per_bin=250, seed=0, device="auto",
                 batch_size=64, name_root="models", key_prefix="", max_positions=None, flush_secs=60,
                 shard=(0, 1)) -> dict:
    from .elo import _read_step, model_key
    from .evaluate import _device
    from .search import MCTS, Evaluator, policy_move

    rows = prepare_rows(list(iter_jsonl(joined)), "stm")   # eligibility does not depend on the score view
    sample = select_sample(rows, n_per_bin, n_cov_per_bin, seed)
    if max_positions:
        sample = sample[:max_positions]
    si, sn = shard
    if sn > 1:
        sample = sample[si::sn]
    log(f"{len(rows):,} eligible positions, {len(sample):,} in the sample")
    dev = str(_device(device))
    results = {}
    for path in models:
        key = model_key(path, name_root, key_prefix)
        step = _read_step(path)
        ev = Evaluator.from_export(str(path), dev)
        results[key] = {}
        for nodes in nodes_list:
            f = bot_path(out_dir, key, nodes, shard)
            d = _read_json(f) or {}
            d.update(key=key, step=step, seed=seed, n_per_bin=n_per_bin, sample=len(sample), batch_size=batch_size)
            d.setdefault("nodes", {})
            results[key][str(nodes)] = d
            done = d["nodes"].setdefault(str(nodes), {})
            todo = [r for r in sample if str(r["id"]) not in done]
            ev.clear_cache()
            search = MCTS(ev, batch_size=batch_size) if nodes > 0 else None
            if search is not None:
                d["round_batch"] = search.round_batch(nodes)
            t0, last, skipped = time.time(), time.time(), 0
            for i, r in enumerate(todo, 1):
                board = rebuild_board(r)
                if board.epd() != r["f"]:
                    skipped += 1
                    continue
                if search is None:
                    mv = policy_move(ev, board)
                else:
                    search.reset()
                    mv = search.search(board, nodes=nodes).best_move
                if mv is not None:
                    done[str(r["id"])] = mv.uci()
                if time.time() - last > flush_secs:
                    last = time.time()
                    _write_json(f, d)
                    el = last - t0
                    log(f"{key} n={nodes}: {i}/{len(todo)} {i / el:.1f} pos/s ETA {el / i * (len(todo) - i):.0f}s")
            _write_json(f, d)
            log(f"{key} n={nodes}: {len(done)} moves, {len(todo) / max(time.time() - t0, 1e-9):.1f} pos/s"
                + (f", {skipped} positions failed to rebuild" if skipped else ""))
        del ev
    return results


# ---------------------------------------------------------------------------
# fit: rating, elo.json, report
# ---------------------------------------------------------------------------
def class_result(out: dict, cls: str) -> dict | None:
    """Convert one analysis node (class, model, nodes) into the elo.json "rapid"/"blitz" dict (loss metric,
    primary variant, Lichess -> chess.com)."""
    pri = out["primary"]
    fit = out[pri]["loss"]
    if fit is None:
        return None
    cc, extra = lichess_to_chesscom(fit["est"], cls)
    lo, _ = lichess_to_chesscom(fit["ci"][0], cls)
    hi, _ = lichess_to_chesscom(fit["ci"][1], cls)
    # extrapolated: the point estimate lies above the strongest human bin or outside the conversion table
    top = max((b["rating"] for b in fit["bins"]), default=float("inf"))
    return {"lichess": round(fit["est"]), "chesscom": round(cc), "ci95": [round(lo), round(hi)],
            "extrapolated": bool(extra or fit["est"] > top), "primary": pri, "positions": fit["positions"]}


def game_entry(per_class: dict, date=None) -> dict:
    ent = {"method": METHOD}
    prim = {v["primary"] for v in per_class.values()}
    ent["primary"] = prim.pop() if len(prim) == 1 else "mixed"
    for cls, v in per_class.items():
        ent[cls] = {k: v[k] for k in ("lichess", "chesscom", "ci95", "extrapolated")}
        if ent["primary"] == "mixed":
            ent[cls]["primary"] = v["primary"]
    ent["positions"] = sum(v["positions"] for v in per_class.values())
    ent["date"] = date or datetime.date.today().isoformat()
    return ent


def _fmt_fit(f):
    return "n/a" if f is None else f"{f['est']:.0f} [{f['ci'][0]:.0f}, {f['ci'][1]:.0f}]"


def write_report(path, analyses: dict, models: dict, meta: dict, pov: str):
    """analyses[cls] = analyze() result; models[key][nodes][cls] = class_result or None."""
    L = ["# Game rating estimate (intrinsic performance rating, Lichess eval DB)", "",
         f"Date {datetime.date.today().isoformat()}; eval-DB score view detected as `{pov}`; "
         f"{meta.get('positions', '?')} joined positions in total. Ratings are Lichess unless marked chess.com; "
         f"conversion: {CHESSGOALS_SOURCE}.", ""]
    for cls in CLASSES:
        an = analyses.get(cls)
        if not an:
            continue
        L += [f"## {cls.capitalize()}", ""]
        for name, h in an["human"].items():
            L += [f"### Human curve, positions: {name} ({h['positions']:,})", ""]
            for metric, lab in (("loss", "log(mean win-prob loss)"), ("t1", "logit(T1 match rate)")):
                c = h[metric]
                if c:
                    L.append(f"- {lab} = {c['a']:.4f} + {c['s']:.6f} * rating  (R^2 {c['r2']:.3f}, {c['bins']} bins)")
            L += ["", "| bin | positions | mean rating | mean loss | T1 | censored |", "|---|---|---|---|---|---|"]
            for t in h["table"]:
                L.append(f"| {t['bin']} | {t['n']} | {t['rating']:.0f} | {t['loss']:.4f} | {t['t1']:.3f} | {t['censored']:.2f} |")
            L.append("")
        for nodes, out in an["nodes"].items():
            L += [f"### Bot, {nodes} nodes (primary variant: {out['primary']})", ""]
            L += ["| variant | loss-based (Lichess) | T1-based (Lichess) | paired positions | bins >= 200 |", "|---|---|---|---|---|"]
            for name in out:
                if name == "primary":
                    continue
                v = out[name]
                L.append(f"| {name} | {_fmt_fit(v['loss'])} | {_fmt_fit(v['t1'])} | {v['paired']} | {v['bins_ge_200']} |")
            L.append("")
            for name in out:
                if name == "primary" or out[name]["loss"] is None:
                    continue
                L += [f"Per-bin estimates, {name}, loss metric:", "",
                      "| bin | n | human loss | bot loss | estimate | se | weight |", "|---|---|---|---|---|---|---|"]
                for t in out[name]["loss"]["bins"]:
                    se = "" if t["se"] is None else f"{t['se']:.0f}"
                    L.append(f"| {t['bin']} | {t['n']} | {t['human']:.4f} | {t['bot']:.4f} | {t['est']:.0f} | {se} | {t['weight']:.2f} |")
                L.append("")
    L += ["## Result (primary variant, loss metric, chess.com scale)", "",
          "| model | nodes | blitz | rapid |", "|---|---|---|---|"]
    for key, per_nodes in models.items():
        for nodes, per_cls in per_nodes.items():
            cell = lambda c: "n/a" if not per_cls.get(c) else (
                f"{per_cls[c]['chesscom']} [{per_cls[c]['ci95'][0]}, {per_cls[c]['ci95'][1]}]"
                f"{' (extrapolated)' if per_cls[c]['extrapolated'] else ''}")
            L.append(f"| {key} | {nodes} | {cell('blitz')} | {cell('rapid')} |")
    L += ["", "## Caveats", "",
          "- Eval-DB positions are not a random sample of game positions (lookups, analysed games, strong players "
          "are over-represented); the coverage>=0.5 variant restricts to whole analysed games.",
          "- Humans play under clock pressure, the bot with fixed nodes and no clock, so the bot is compared with "
          "humans at their blitz/rapid level of play, not their best.",
          "- Moves outside the listed PVs are scored as the worst listed line (a lower bound on the loss; the "
          "same rule for humans and bot).",
          "- The chess.com value follows from a population correspondence of two rating pools, not a rule; beyond "
          "the end of the table rating differences are carried over 1:1.",
          "- Estimates beyond ~2600 Lichess rest on few human positions and on extrapolation of the curve.",
          "- The confidence interval covers sampling noise of the positions only, not these systematic effects.", ""]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(L), encoding="utf-8")


def run_fit(joined, bot_files, elo_json=None, report=None, pov="auto", min_bin=100, n_boot=200, seed=0) -> dict:
    rows_raw = list(iter_jsonl(joined))
    if pov == "auto":
        pov = detect_pov(rows_raw)
    log(f"{len(rows_raw):,} positions, eval-DB score view: {pov}")
    rows = prepare_rows(rows_raw, pov)
    log(f"{len(rows):,} usable positions (ply >= 16, no mate, |cp| <= {CP_MAX_ABS})")
    bots = [_read_json(f) for f in bot_files]
    bots = [b for b in bots if b and b.get("nodes")]
    by_nodes: dict = {}   # shards of one (model, nodes) are merged
    for b in bots:
        for n, mv in b["nodes"].items():
            by_nodes.setdefault((b["key"], n), {}).update({int(i): m for i, m in mv.items()})
    analyses = {}
    for cls in CLASSES:
        crow = [r for r in rows if r["c"] == cls]
        if crow:
            analyses[cls] = analyze(crow, by_nodes, cls, min_bin, n_boot, seed)
    results, models = {}, {}
    for b in bots:
        key = b["key"]
        ent = results.setdefault(key, {"step": b.get("step"), "nodes": {}})
        for nodes in b["nodes"]:
            per_cls = {c: r for c, an in analyses.items() if (r := class_result(an["nodes"][(key, nodes)], c))}
            models.setdefault(key, {})[nodes] = per_cls
            if per_cls:
                ent["nodes"][nodes] = {"game": game_entry(per_cls)}
    if elo_json:
        from .elo import merge_into

        merge_into(elo_json, {k: v for k, v in results.items() if v["nodes"]})
        log(f"merged into {elo_json}")
    if report:
        for an in analyses.values():   # report sections are labelled "model @ nodes"
            an["nodes"] = {f"{k[0]} @ {k[1]}": v for k, v in an["nodes"].items()}
        meta = _read_json(str(joined) + ".meta.json", {}) or {"positions": len(rows_raw)}
        write_report(report, analyses, models, meta, pov)
        log(f"report {report}")
    return {"results": results, "analyses": analyses, "pov": pov}


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(prog="chessnet.gamerating", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("collect", help="CPU: PGN months -> candidates -> eval-DB join -> joined.jsonl.zst")
    p.add_argument("--pgn", nargs="+", required=True)
    p.add_argument("--eval-db", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--steps", default="plan,parse,join", help="subset of plan,parse,join (rerun join without reparsing)")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target-joined", type=int, default=600, help="joined positions wanted per bin and class")
    p.add_argument("--margin", type=float, default=3.0, help="candidate safety factor over 1/coverage")
    p.add_argument("--p-full", type=float, default=0.3, help="share of kept games taken with all plies")
    p.add_argument("--k", type=int, default=4, help="random plies per other game")
    p.add_argument("--max-candidates", type=int, default=15_000_000)
    p.add_argument("--games-per-block", type=int, default=5000)
    p.add_argument("--max-games", type=int, default=None, help="per month, for tests")
    p.add_argument("--eval-lines", type=int, default=EVAL_DB_LINES, help="line count of the eval DB (progress/ETA)")
    p.add_argument("--max-eval-lines", type=int, default=None)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("botmoves", help="GPU: bot move per sampled position and node count")
    p.add_argument("--joined", required=True)
    p.add_argument("--model", nargs="+", required=True)
    p.add_argument("--nodes", nargs="+", type=int, default=[0, 50, 200, 800])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--n-per-bin", type=int, default=400)
    p.add_argument("--n-cov-per-bin", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="auto")
    p.add_argument("--name-root", default="models")
    p.add_argument("--key-prefix", default="")
    p.add_argument("--max-positions", type=int, default=None)
    p.add_argument("--shard", default="0/1", help="i/n: play every n-th sampled position starting at i")

    p = sub.add_parser("fit", help="CPU: human curve, bot rating, elo.json merge, report")
    p.add_argument("--joined", required=True)
    p.add_argument("--bot", nargs="*", default=[], help="botmoves_*.json files (globs allowed)")
    p.add_argument("--elo-json", default=None)
    p.add_argument("--report", default=None)
    p.add_argument("--pov", choices=["auto", "stm", "white"], default="auto")
    p.add_argument("--min-bin", type=int, default=100)
    p.add_argument("--boot", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)

    a = ap.parse_args(argv)
    if a.cmd == "collect":
        meta = run_collect(a.pgn, a.eval_db, a.out_dir, tuple(s for s in a.steps.split(",") if s), a.workers,
                           a.seed, a.target_joined, a.margin, a.p_full, a.k, a.max_candidates, a.games_per_block,
                           a.max_games, a.eval_lines, a.max_eval_lines, a.force)
        log(f"done: {({k: v for k, v in meta.items() if k not in ('cells',)})}")
        return meta
    if a.cmd == "botmoves":
        return run_botmoves(a.joined, a.model, a.nodes, a.out_dir, a.n_per_bin, a.n_cov_per_bin, a.seed, a.device,
                            a.batch_size, a.name_root, a.key_prefix, a.max_positions,
                            shard=tuple(int(x) for x in a.shard.split("/")))
    files = [f for pat in a.bot for f in (sorted(glob.glob(pat)) or [pat])]
    out = run_fit(a.joined, files, a.elo_json, a.report, a.pov, a.min_bin, a.boot, a.seed)
    print(json.dumps(out["results"], indent=2))
    return out


if __name__ == "__main__":
    main()
