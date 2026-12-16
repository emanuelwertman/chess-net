"""Elo estimate from Lichess puzzles (DESIGN.md section 10.1).

    python -m chessnet.elo sample --puzzles lichess_db_puzzle.csv.zst --n 1000 --out sample.csv
    python -m chessnet.elo rate   --puzzles P.csv[.zst] --model A.pt [B.pt ...] --nodes 0 50 200 800 --out models/elo.json
    python -m chessnet.elo match  --a A.pt:400 --b B.pt:400 --games 40
    python -m chessnet.elo merge  --into models/elo.json other_elo.json

The engine's rating R is the maximum-likelihood fit of P(solve | puzzle rating r) = 1 / (1 + 10^((r - R)/400)).
It is a puzzle-based, approximate number, not a FIDE/Lichess game rating.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
import random
import sys
import time
from pathlib import Path

LN10_400 = math.log(10.0) / 400.0
ELO_LO, ELO_HI = -500.0, 4500.0
METHOD = "lichess-puzzle-mle"
NOTE = ("Puzzle-based approximate rating (max-likelihood fit to Lichess puzzle ratings); "
        "not a FIDE or Lichess game rating.")


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------
def sample_puzzles(path, n=1000, seed=0, min_rating=600, max_rating=3000, max_rd=90, min_plays=300,
                   scan_limit=400000, out=None, bin_width=100) -> list[dict]:
    """Rating-stratified deterministic sample (seeded reservoir per 100-point bin)."""
    from .evaluate import iter_puzzles

    edges = list(range(int(min_rating), int(max_rating), bin_width))
    nb = len(edges)
    if nb == 0:
        raise ValueError("empty rating range")
    per_bin = max(1, math.ceil(n / nb))
    rng = random.Random(seed)
    res: list[list] = [[] for _ in range(nb)]
    seen = [0] * nb
    fields = None
    for row in iter_puzzles(path, scan_limit):
        if fields is None:
            fields = list(row.keys())
        try:
            r = int(float(row["Rating"]))
            if float(row.get("RatingDeviation") or 1e9) > max_rd or int(float(row.get("NbPlays") or 0)) < min_plays:
                continue
        except (ValueError, KeyError, TypeError):
            continue
        if not (min_rating <= r < max_rating):
            continue
        b = (r - int(min_rating)) // bin_width
        seen[b] += 1
        if len(res[b]) < per_bin:
            res[b].append(row)
        else:
            j = rng.randrange(seen[b])
            if j < per_bin:
                res[b][j] = row
    rows = [r for b in res for r in b]
    if len(rows) > n:  # drop the surplus at random (keeps bins within one puzzle of each other mostly)
        drop = set(rng.sample(range(len(rows)), len(rows) - n))
        rows = [r for i, r in enumerate(rows) if i not in drop]
    rng.shuffle(rows)  # so progress / ETA during a run is representative
    if out:
        write_sample(out, rows, fields)
    return rows


def write_sample(out, rows, fields=None):
    fields = fields or (list(rows[0].keys()) if rows else [])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    tmp = f"{out}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out)


# ---------------------------------------------------------------------------
# fit
# ---------------------------------------------------------------------------
def _p_solve(ratings, R):
    return [1.0 / (1.0 + 10.0 ** ((r - R) / 400.0)) for r in ratings]


def fit_rating(ratings, solved, lo=ELO_LO, hi=ELO_HI) -> dict:
    """MLE of R under the Elo logistic model. Returns dict(elo, se, ci95_low, ci95_high, n, solve_rate, censored)."""
    ratings = [float(r) for r in ratings]
    solved = [1 if s else 0 for s in solved]
    n = len(ratings)
    if n == 0 or n != len(solved):
        raise ValueError("need equal-length, non-empty ratings and solved")
    k = sum(solved)
    out = {"elo": None, "se": None, "ci95_low": None, "ci95_high": None, "n": n, "solve_rate": k / n,
           "censored": None}
    if k == n or k == 0:  # likelihood is monotone: MLE is at infinity
        out["censored"] = "above" if k == n else "below"
        out["elo"] = hi if k == n else lo
        return out
    a, b = lo, hi  # score g(R) = sum(solved - p) is decreasing in R
    for _ in range(100):
        m = 0.5 * (a + b)
        g = k - sum(_p_solve(ratings, m))
        if g > 0:
            a = m
        else:
            b = m
    R = 0.5 * (a + b)
    ps = _p_solve(ratings, R)
    info = sum(p * (1 - p) for p in ps) * LN10_400 ** 2
    se = 1.0 / math.sqrt(info) if info > 0 else float("inf")
    out.update(elo=R, se=se, ci95_low=R - 1.96 * se, ci95_high=R + 1.96 * se)
    if R <= lo + 1e-6:
        out["censored"] = "below"
    elif R >= hi - 1e-6:
        out["censored"] = "above"
    return out


# ---------------------------------------------------------------------------
# JSON results
# ---------------------------------------------------------------------------
def model_key(path, name_root="models", key_prefix="") -> str:
    """Key used by the web server's /api/models: path relative to the models dir (+ optional prefix)."""
    p = Path(path).resolve()
    try:
        return key_prefix + p.relative_to(Path(name_root).resolve()).as_posix()
    except ValueError:
        return p.name


def _empty() -> dict:
    return {"method": METHOD, "note": NOTE, "models": {}}


def load_results(path) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if isinstance(d, dict) and isinstance(d.get("models"), dict):
            d.setdefault("method", METHOD)
            d.setdefault("note", NOTE)
            return d
    except (OSError, ValueError):
        pass
    return _empty()


def _write_json(path, d):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def merge_models(dst: dict, models: dict) -> dict:
    """Merge ``models`` ({key: {step, nodes:{n: entry}}}) into the results dict ``dst`` in place."""
    for key, m in models.items():
        cur = dst["models"].setdefault(key, {"step": None, "nodes": {}})
        if m.get("step") is not None or "step" not in cur:
            cur["step"] = m.get("step")
        nodes = cur.setdefault("nodes", {})
        for n, ent in m.get("nodes", {}).items():  # per field, so puzzle and game-rating results coexist
            nodes.setdefault(n, {}).update(ent)
    return dst


def merge_into(path, models: dict) -> dict:
    d = load_results(path)
    merge_models(d, models)
    _write_json(path, d)
    return d


def merge_files(dst_path, src_path) -> dict:
    return merge_into(dst_path, load_results(src_path)["models"])


def entry(fit: dict, date=None) -> dict:
    return {"elo": None if fit["elo"] is None else round(fit["elo"], 1),
            "ci95": None if fit["se"] is None else round(1.96 * fit["se"], 1),
            "puzzles": fit["n"], "solve_rate": round(fit["solve_rate"], 4), "censored": fit["censored"],
            "date": date or datetime.date.today().isoformat()}


# ---------------------------------------------------------------------------
# rate
# ---------------------------------------------------------------------------
def _read_step(path):
    import torch

    try:
        ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except Exception:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    step = ck.get("step") if isinstance(ck, dict) else None
    return int(step) if step is not None else None


def load_sample(puzzles, sample_n=1000, sample_file=None, seed=0, **kw) -> list[dict]:
    """Rows to rate on. ``sample_file`` is reused if it exists, else created from ``puzzles``.
    ``sample_n <= 0`` uses every row of ``puzzles`` as is (already a sample CSV)."""
    from .evaluate import iter_puzzles

    if sample_file and os.path.exists(sample_file):
        return list(iter_puzzles(sample_file))
    if sample_n <= 0:
        return list(iter_puzzles(puzzles))
    return sample_puzzles(puzzles, n=sample_n, seed=seed, out=sample_file, **kw)


def solve_all(evaluator, rows, nodes, batch_size=64, progress=True, label="") -> tuple[list, list, float]:
    from .evaluate import solve_puzzle
    from .search import MCTS

    search = MCTS(evaluator, batch_size=batch_size) if nodes > 0 else None
    ratings, solved = [], []
    t0 = time.time()
    for i, row in enumerate(rows, 1):
        try:
            r = float(row["Rating"])
            ok = solve_puzzle(evaluator, row["FEN"], row["Moves"].split(), nodes, batch_size, search)
        except (ValueError, KeyError):
            continue  # malformed row
        ratings.append(r)
        solved.append(ok)
        if progress and i % 100 == 0 and i < len(rows):
            el = time.time() - t0
            eta = el / i * (len(rows) - i)
            print(f"  {label} {i}/{len(rows)} solved {sum(solved) / len(solved):.3f}  "
                  f"{i / el:.1f} puzzles/s  ETA {eta:.0f}s", file=sys.stderr, flush=True)
    return ratings, solved, time.time() - t0


def run_rate(models, nodes_list, rows, device="auto", batch_size=64, out=None, name_root="models",
             key_prefix="", progress=True) -> dict:
    from .evaluate import _device
    from .search import Evaluator

    dev = str(_device(device))
    results: dict = {}
    table = []
    for path in models:
        key = model_key(path, name_root, key_prefix)
        step = _read_step(path)
        ev = Evaluator.from_export(str(path), dev)
        ent = results.setdefault(key, {"step": step, "nodes": {}})
        for nodes in nodes_list:
            ev.clear_cache()
            ratings, solved, secs = solve_all(ev, rows, nodes, batch_size, progress, f"{key} n={nodes}")
            fit = fit_rating(ratings, solved)
            ent["nodes"][str(nodes)] = entry(fit)
            table.append((key, nodes, fit, len(ratings) / max(secs, 1e-9)))
            if out:  # merge after every setting so a killed job keeps partial results
                merge_into(out, results)
        del ev
    print(f"{'model':44s} {'nodes':>6s} {'puzzles':>8s} {'solve':>7s} {'Elo +- 95%':>16s} {'puz/s':>7s}")
    for key, nodes, fit, pps in table:
        if fit["se"] is None:
            es = f"{'>' if fit['censored'] == 'above' else '<'}{fit['elo']:.0f} (censored)"
        else:
            es = f"{fit['elo']:.0f} +- {1.96 * fit['se']:.0f}"
        print(f"{key:44s} {nodes:6d} {fit['n']:8d} {fit['solve_rate']:7.3f} {es:>16s} {pps:7.1f}")
    return results


# ---------------------------------------------------------------------------
# match
# ---------------------------------------------------------------------------
def parse_player(s: str):
    path, _, nodes = s.rpartition(":")
    if not path or not nodes.isdigit():
        raise ValueError(f"player must be MODEL.pt:NODES, got {s!r}")
    return path, int(nodes)


def run_match(a: str, b: str, games=40, device="auto", batch_size=32, pgn_out=None, max_plies=300,
              verbose=True) -> dict:
    import chess
    import chess.pgn

    from . import evaluate as E
    from .search import MCTS, Evaluator, policy_move

    (pa, na), (pb, nb) = parse_player(a), parse_player(b)
    dev = str(E._device(device))
    eva, evb = Evaluator.from_export(pa, dev), Evaluator.from_export(pb, dev)
    mcts_a, mcts_b = MCTS(eva, batch_size=batch_size), MCTS(evb, batch_size=batch_size)

    def b_move(board):  # B's tree is reset every move: simple and always in sync
        if nb <= 0:
            return policy_move(evb, board)
        mcts_b.reset()
        return mcts_b.search(board, nodes=nb).best_move

    w = d = l = 0
    pgns = []
    for g in range(games):
        opening = E.OPENINGS[(g // 2) % len(E.OPENINGS)].split()
        a_white = g % 2 == 0
        res, board = E.play_game(mcts_a, b_move, opening, a_white, nodes=na, max_plies=max_plies)
        w += res == "win"
        d += res == "draw"
        l += res == "loss"
        if verbose:
            print(f"game {g + 1}/{games}: A {'white' if a_white else 'black'} {res}  (W{w} D{d} L{l})",
                  file=sys.stderr, flush=True)
        if pgn_out:
            game = chess.pgn.Game.from_board(board)
            game.headers["White"], game.headers["Black"] = (("A", "B") if a_white else ("B", "A"))
            game.headers["Result"] = board.result(claim_draw=True) if board.outcome(claim_draw=True) else "1/2-1/2"
            pgns.append(game)
    if pgn_out:
        with open(pgn_out, "w") as f:
            for game in pgns:
                print(game, file=f, end="\n\n")
    n = w + d + l
    diff, err = E.elo_diff_ci(w, d, l)
    return {"a": a, "b": b, "games": n, "wins": int(w), "draws": int(d), "losses": int(l),
            "score": (w + 0.5 * d) / n if n else 0.0, "elo_diff": diff, "elo_error_95": err}


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(prog="chessnet.elo")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("sample", help="write a rating-stratified puzzle sample CSV")
    p.add_argument("--puzzles", required=True)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--scan-limit", type=int, default=400000)

    p = sub.add_parser("rate", help="fit puzzle Elo for models x node counts")
    p.add_argument("--puzzles", required=True, help="puzzle csv[.zst], or a sample csv together with --sample-n 0")
    p.add_argument("--sample-n", type=int, default=1000, help="stratified sample size; 0 = use every row as is")
    p.add_argument("--sample-file", default=None, help="reuse this sample CSV if it exists, else create it")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", nargs="+", required=True)
    p.add_argument("--nodes", nargs="+", type=int, default=[0, 50, 200, 800])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="models/elo.json")
    p.add_argument("--name-root", default="models", help="model keys are paths relative to this dir")
    p.add_argument("--key-prefix", default="", help="prepended to keys, e.g. large_pvc/ when --name-root is the run dir")

    p = sub.add_parser("match", help="relative Elo between two players (MODEL.pt:NODES)")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--games", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="auto")
    p.add_argument("--pgn-out", default=None)

    p = sub.add_parser("merge", help="merge elo json files into --into")
    p.add_argument("--into", required=True)
    p.add_argument("src", nargs="+")

    a = ap.parse_args(argv)
    if a.cmd == "sample":
        rows = sample_puzzles(a.puzzles, a.n, a.seed, scan_limit=a.scan_limit, out=a.out)
        print(f"wrote {len(rows)} puzzles to {a.out}")
        return rows
    if a.cmd == "rate":
        rows = load_sample(a.puzzles, a.sample_n, a.sample_file, a.seed)
        if not rows:
            sys.exit("no puzzles")
        print(f"{len(rows)} puzzles", file=sys.stderr)
        return run_rate(a.model, a.nodes, rows, a.device, a.batch_size, a.out, a.name_root, a.key_prefix)
    if a.cmd == "match":
        out = run_match(a.a, a.b, a.games, a.device, a.batch_size, a.pgn_out)
        print(json.dumps(out, indent=2))
        return out
    for s in a.src:
        merge_files(a.into, s)
    print(f"merged into {a.into}")


if __name__ == "__main__":
    main()
