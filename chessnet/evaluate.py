"""Evaluation tools (DESIGN.md section 10).

    python -m chessnet.evaluate val     --model export.pt --data DIR [--max-positions N]
    python -m chessnet.evaluate puzzles --model export.pt --puzzles FILE.csv[.zst] [--limit N] [--nodes 0|N]
    python -m chessnet.evaluate match   --model export.pt --stockfish PATH --elo 1800 --games 50 [--nodes 800]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import shutil
import sys
import time

import chess
import chess.engine
import chess.pgn
import numpy as np
import torch

from . import device as dv
from .encoding import unpack_planes
from .search import MCTS, Evaluator, policy_move


def _device(name: str) -> torch.device:
    if name == "auto":
        name = dv.accel_type()
    return torch.device(name)


# ---------------------------------------------------------------------------
# val
# ---------------------------------------------------------------------------
def make_targets(result: torch.Tensor, q: torch.Tensor, result_weight: float = 0.5,
                 draw_scale: float = 0.5):
    """Soft WDL targets as in DESIGN.md section 6 -> (target [B,3] float32, value_mask bool[B])."""
    has_r = result != -128
    has_q = ~torch.isnan(q)
    t_r = torch.zeros(result.shape[0], 3, dtype=torch.float32, device=result.device)
    idx = (1 - result.to(torch.int64)).clamp(0, 2)  # 1 -> W(0), 0 -> D(1), -1 -> L(2)
    t_r.scatter_(1, idx[:, None], 1.0)
    qq = torch.nan_to_num(q.float(), nan=0.0)
    d = draw_scale * (1.0 - qq.abs())
    t_q = torch.stack([(1 + qq) / 2 - d / 2, d, (1 - qq) / 2 - d / 2], dim=-1)
    both = result_weight * t_r + (1 - result_weight) * t_q
    tgt = torch.where((has_r & has_q)[:, None], both,
                      torch.where(has_r[:, None], t_r, torch.where(has_q[:, None], t_q, torch.full_like(t_r, 1 / 3))))
    return tgt, has_r | has_q


def run_val(model, data, device="cpu", max_positions=None, batch_size=1024, result_weight=0.5,
            draw_scale=0.5, amp=True) -> dict:
    from .shards import list_shards, load_shard

    import os
    dev = _device(device) if not isinstance(device, torch.device) else device
    paths = [data] if (isinstance(data, (str, os.PathLike)) and str(data).endswith(".npz")) else list_shards(data)
    if not paths:
        raise FileNotFoundError(f"no shards under {data}")
    model = model.to(dev).eval()
    use_amp = amp and dev.type in ("cuda", "xpu")
    tot = dict(n=0, top1=0, top5=0, vn=0, vce=0.0, vmse=0.0, pce=0.0)
    t0 = time.time()
    with torch.inference_mode():
        for path in paths:
            sh = load_shard(path)
            n_sh = len(sh["move"])
            for s in range(0, n_sh, batch_size):
                if max_positions is not None and tot["n"] >= max_positions:
                    break
                e = min(s + batch_size, n_sh)
                if max_positions is not None:
                    e = min(e, s + max_positions - tot["n"])
                bb = torch.from_numpy(sh["bb"][s:e]).to(dev)
                meta = torch.from_numpy(sh["meta"][s:e]).to(dev)
                mv = torch.from_numpy(sh["move"][s:e].astype(np.int64)).to(dev)
                res = torch.from_numpy(sh["result"][s:e]).to(dev)
                q = torch.from_numpy(sh["q"][s:e].astype(np.float32)).to(dev)
                x = unpack_planes(bb, meta)
                if dev.type in ("cuda", "xpu"):
                    x = x.contiguous(memory_format=torch.channels_last)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                    pol, val = model(x)
                pol, val = pol.float(), val.float()
                top5 = pol.topk(5, dim=-1).indices
                tot["top1"] += (top5[:, 0] == mv).sum().item()
                tot["top5"] += (top5 == mv[:, None]).any(dim=1).sum().item()
                tot["pce"] += torch.nn.functional.cross_entropy(pol, mv, reduction="sum").item()
                tgt, mask = make_targets(res, q, result_weight, draw_scale)
                logp = torch.log_softmax(val, dim=-1)
                ce = -(tgt * logp).sum(-1)
                p = logp.exp()
                mse = ((p[:, 0] - p[:, 2]) - (tgt[:, 0] - tgt[:, 2])) ** 2
                tot["vce"] += ce[mask].sum().item()
                tot["vmse"] += mse[mask].sum().item()
                tot["vn"] += int(mask.sum().item())
                tot["n"] += e - s
            if max_positions is not None and tot["n"] >= max_positions:
                break
    n, vn = max(tot["n"], 1), max(tot["vn"], 1)
    out = {"positions": tot["n"], "policy_top1": tot["top1"] / n, "policy_top5": tot["top5"] / n,
           "policy_ce": tot["pce"] / n, "value_positions": tot["vn"], "value_ce": tot["vce"] / vn,
           "value_mse": tot["vmse"] / vn, "seconds": time.time() - t0}
    return out


# ---------------------------------------------------------------------------
# puzzles
# ---------------------------------------------------------------------------
def iter_csv_lines(path):
    """Yield text lines of a .csv or .csv.zst file; tolerates a truncated zstd stream."""
    path = str(path)
    if not path.endswith(".zst"):
        with open(path, "r", encoding="utf-8", newline="") as f:
            for line in f:
                yield line
        return
    import zstandard

    dec = zstandard.ZstdDecompressor().decompressobj()
    buf = b""
    clean = True
    with open(path, "rb") as fh:
        # Lichess files start with a skippable frame (magic 0x184D2A5x) that decompressobj rejects
        while True:
            head = fh.read(8)
            if len(head) == 8 and (int.from_bytes(head[:4], "little") & 0xFFFFFFF0) == 0x184D2A50:
                fh.seek(int.from_bytes(head[4:], "little"), 1)
                continue
            fh.seek(-len(head), 1)
            break
        while True:
            comp = fh.read(1 << 20)
            if not comp:
                break
            try:
                buf += dec.decompress(comp)
            except zstandard.ZstdError:
                clean = False  # corrupt data: keep what we have
                break
            cut = buf.rfind(b"\n")
            if cut >= 0:
                for line in buf[:cut + 1].decode("utf-8", "replace").splitlines(keepends=True):
                    yield line
                buf = buf[cut + 1:]
    # a stream cut off mid-frame simply ends early; the partial trailing line is dropped
    if clean and buf and getattr(dec, "eof", True):
        yield buf.decode("utf-8", "replace")


def iter_puzzles(path, limit=None):
    """Yield dict rows (PuzzleId, FEN, Moves, Rating, ...) from a puzzle CSV."""
    n = 0
    for row in csv.DictReader(iter_csv_lines(path)):
        if not row.get("FEN") or not row.get("Moves"):
            continue
        yield row
        n += 1
        if limit is not None and n >= limit:
            return


RATING_BUCKETS = [("<1000", 0, 1000), ("1000-1500", 1000, 1500), ("1500-2000", 1500, 2000),
                  ("2000-2500", 2000, 2500), ("2500+", 2500, 10 ** 9)]


def solve_puzzle(evaluator: Evaluator, fen: str, moves: list[str], nodes: int = 0, batch_size: int = 32,
                 mcts: MCTS | None = None) -> bool:
    """True if every solver move matches (or delivers checkmate)."""
    board = chess.Board(fen)
    ucis = [chess.Move.from_uci(m) for m in moves]
    board.push(ucis[0])  # opponent's move that creates the puzzle
    search = None
    if nodes > 0:
        search = mcts if mcts is not None else MCTS(evaluator, batch_size=batch_size)
        search.reset()
    for i in range(1, len(ucis), 2):
        if nodes > 0:
            res = search.search(board, nodes=nodes)
            mv = res.best_move
        else:
            mv = policy_move(evaluator, board)
        if mv != ucis[i]:
            board.push(mv)
            return board.is_checkmate()
        board.push(mv)
        if search is not None:
            search.advance(mv)
        if i + 1 < len(ucis):
            board.push(ucis[i + 1])
            if search is not None:
                search.advance(ucis[i + 1])
    return True


def run_puzzles(evaluator: Evaluator, path, limit=None, nodes=0, batch_size=32, verbose=True) -> dict:
    solved = {b[0]: 0 for b in RATING_BUCKETS}
    total = {b[0]: 0 for b in RATING_BUCKETS}
    n = ok = 0
    t0 = time.time()
    search = MCTS(evaluator, batch_size=batch_size) if nodes > 0 else None
    for row in iter_puzzles(path, limit):
        try:
            rating = int(row.get("Rating") or 0)
            good = solve_puzzle(evaluator, row["FEN"], row["Moves"].split(), nodes, batch_size, search)
        except (ValueError, KeyError):
            continue  # malformed row
        name = next(b[0] for b in RATING_BUCKETS if b[1] <= rating < b[2])
        total[name] += 1
        solved[name] += good
        n += 1
        ok += good
        if verbose and n % 200 == 0:
            print(f"  {n} puzzles, solve rate {ok / n:.3f}  ({n / (time.time() - t0):.1f}/s)", file=sys.stderr)
    return {"puzzles": n, "solved": ok, "solve_rate": ok / n if n else 0.0,
            "buckets": {k: {"n": total[k], "solved": solved[k], "rate": solved[k] / total[k] if total[k] else None}
                        for k in total},
            "nodes": nodes, "seconds": time.time() - t0}


# ---------------------------------------------------------------------------
# match
# ---------------------------------------------------------------------------
OPENINGS = [
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6",              # Ruy Lopez
    "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5",              # Italian
    "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4 f3d4 g8f6",    # Scotch
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6",    # Sicilian Najdorf-ish
    "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 e7e6",    # Sicilian
    "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6",              # French
    "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 c8f5",    # Caro-Kann
    "e2e4 d7d5 e4d5 d8d5 b1c3 d5a5",              # Scandinavian
    "e2e4 g8f6 e4e5 f6d5 d2d4 d7d6",              # Alekhine
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6",              # QGD
    "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6",              # Slav
    "d2d4 g8f6 c2c4 e7e6 g1f3 b7b6",              # Queen's Indian
    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6",    # King's Indian
    "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4",              # Nimzo-Indian
    "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6",              # English
    "g1f3 d7d5 g2g3 g8f6 f1g2 e7e6",              # Reti
    "d2d4 f7f5 g2g3 g8f6 f1g2 e7e6",              # Dutch
    "e2e4 e7e5 g1f3 g8f6 f3e5 d7d6 e5f3 f6e4",    # Petrov
    "d2d4 d7d5 g1f3 g8f6 c1f4 e7e6",              # London
    "e2e4 b8c6 d2d4 d7d5 e4e5 c8f5",              # Nimzowitsch
]


def elo_from_score(s: float) -> float:
    s = min(max(s, 1e-3), 1 - 1e-3)
    return -400.0 * math.log10(1.0 / s - 1.0)


def elo_diff_ci(w: int, d: int, l: int):
    """(elo difference, 95% half-width) from W/D/L via the trinomial score variance."""
    n = w + d + l
    if n == 0:
        return 0.0, float("inf")
    s = (w + 0.5 * d) / n
    var = (w * (1 - s) ** 2 + d * (0.5 - s) ** 2 + l * (0 - s) ** 2) / n
    se = math.sqrt(var / n)
    lo, hi = elo_from_score(s - 1.96 * se), elo_from_score(s + 1.96 * se)
    return elo_from_score(s), (hi - lo) / 2.0


def play_game(mcts: MCTS, opponent_move, opening: list[str], we_white: bool, nodes=800,
              max_plies=300, movetime=None):
    """Play one game. ``opponent_move(board) -> chess.Move``. Returns (result str from our view
    '1-0'/'0-1'/'1/2-1/2' as score string 'win'/'draw'/'loss', board)."""
    board = chess.Board()
    mcts.reset()
    for u in opening:
        mv = chess.Move.from_uci(u)
        board.push(mv)
    ours = chess.WHITE if we_white else chess.BLACK
    while True:
        out = board.outcome(claim_draw=True)
        if out is not None:
            if out.winner is None:
                return "draw", board
            return ("win" if out.winner == ours else "loss"), board
        if board.ply() >= max_plies:
            return "draw", board
        if board.turn == ours:
            res = mcts.search(board, nodes=nodes if movetime is None else None, movetime=movetime)
            mv = res.best_move
            board.push(mv)
            mcts.advance(mv)
        else:
            mv = opponent_move(board)
            board.push(mv)
            mcts.advance(mv)


def run_match(evaluator: Evaluator, stockfish: str, elo: int = 1800, games: int = 50, nodes: int = 800,
              sf_movetime: float = 0.1, batch_size: int = 32, pgn_out: str | None = None,
              max_plies: int = 300, verbose=True) -> dict:
    sf = chess.engine.SimpleEngine.popen_uci(stockfish)
    pgn_games = []
    w = d = l = 0
    try:
        opts = sf.options
        cfg = {}
        if "UCI_LimitStrength" in opts:
            cfg["UCI_LimitStrength"] = True
        if "UCI_Elo" in opts:
            o = opts["UCI_Elo"]
            e = elo
            if o.min is not None:
                e = max(e, o.min)
            if o.max is not None:
                e = min(e, o.max)
            cfg["UCI_Elo"] = e
        sf.configure(cfg)
        limit = chess.engine.Limit(time=sf_movetime)
        mcts = MCTS(evaluator, batch_size=batch_size)
        for g in range(games):
            opening = OPENINGS[(g // 2) % len(OPENINGS)].split()
            we_white = g % 2 == 0
            res, board = play_game(mcts, lambda b: sf.play(b, limit).move, opening, we_white, nodes, max_plies)
            w += res == "win"
            d += res == "draw"
            l += res == "loss"
            if verbose:
                print(f"game {g + 1}/{games}: {'white' if we_white else 'black'} {res}  (W{w} D{d} L{l})",
                      file=sys.stderr)
            if pgn_out:
                game = chess.pgn.Game.from_board(board)
                game.headers["White"] = "ChessNet" if we_white else f"Stockfish({cfg.get('UCI_Elo', 'full')})"
                game.headers["Black"] = f"Stockfish({cfg.get('UCI_Elo', 'full')})" if we_white else "ChessNet"
                game.headers["Result"] = board.result(claim_draw=True) if board.outcome(claim_draw=True) else "1/2-1/2"
                pgn_games.append(game)
    finally:
        try:
            sf.quit()
        except Exception:
            pass
    if pgn_out and pgn_games:
        with open(pgn_out, "w") as f:
            for game in pgn_games:
                print(game, file=f, end="\n\n")
    n = w + d + l
    diff, err = elo_diff_ci(w, d, l)
    return {"games": n, "wins": int(w), "draws": int(d), "losses": int(l),
            "score": (w + 0.5 * d) / n if n else 0.0, "elo_diff": diff, "elo_error_95": err,
            "stockfish_elo": cfg.get("UCI_Elo"), "est_elo": (cfg.get("UCI_Elo") or elo) + diff}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(prog="chessnet.evaluate")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--model", required=True)
        p.add_argument("--device", default="auto")

    p = sub.add_parser("val")
    common(p)
    p.add_argument("--data", required=True, nargs="+", help="one or more shard directories")
    p.add_argument("--max-positions", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--result-weight", type=float, default=0.5)
    p.add_argument("--draw-scale", type=float, default=0.5)

    p = sub.add_parser("puzzles")
    common(p)
    p.add_argument("--puzzles", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--nodes", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=32)

    p = sub.add_parser("match")
    common(p)
    p.add_argument("--stockfish", default=shutil.which("stockfish"))
    p.add_argument("--elo", type=int, default=1800)
    p.add_argument("--games", type=int, default=50)
    p.add_argument("--nodes", type=int, default=800)
    p.add_argument("--sf-movetime", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--pgn-out", default=None)

    a = ap.parse_args(argv)
    dev = _device(a.device)
    if a.cmd == "val":
        from .model import load_exported

        model, _ = load_exported(a.model, dev)
        out = run_val(model, a.data[0] if len(a.data) == 1 else a.data, dev, a.max_positions, a.batch_size, a.result_weight, a.draw_scale)
    else:
        evaluator = Evaluator.from_export(a.model, str(dev))
        if a.cmd == "puzzles":
            out = run_puzzles(evaluator, a.puzzles, a.limit, a.nodes, a.batch_size)
        else:
            if not a.stockfish:
                sys.exit("stockfish not found: pass --stockfish PATH")
            out = run_match(evaluator, a.stockfish, a.elo, a.games, a.nodes, a.sf_movetime, a.batch_size,
                            a.pgn_out)
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
