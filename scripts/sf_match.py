"""Rate the bot against Stockfish's calibrated weak mode (UCI_LimitStrength + UCI_Elo).

Stockfish's UCI_Elo is calibrated at 120s+1s and anchored to CCRL 40/4. Its weak move is chosen once, at search depth
1 + int(level) with level = f(UCI_Elo) (src/search.h, Skill); deeper iterations never change it. So a search to
max(that depth, 10) gives the same move choice as the calibration clock at a fraction of the wall time (the extra
depth only makes the reported score usable for adjudication). The bot plays exactly as in the web UI: fixed nodes per move, a fresh tree every move
(no reuse), temperature 0.  ``--search "key=value,..."`` changes the bot's search (same keys as scripts/mcts_match.py:
c_puct, fpu_reduction, batch_size, ..., solver, root_policy_temperature, c_puct_factor, draw_score, policy_temperature
and tree_reuse=1, which keeps the tree across the bot's moves and Stockfish's replies); the options are recorded in
<out>/config.json and every summary entry.

The Stockfish level is adaptive: each new game of a setting uses the current maximum-likelihood estimate of that
setting (rounded to 25, clamped to Stockfish's 1320..3190), so games concentrate near the 50% point where they carry
the most information. The final rating per setting is the MLE over all its games (Elo logistic, draws = 1/2) with a
Fisher-information 95% interval.

    python scripts/sf_match.py --model models/large_pvc/export.pt --stockfish tools/stockfish/stockfish-... \
        --settings 0:240:2200 200:240:2700 800:160:2950 --workers 6 --torch-threads 2 --out data/sfmatch
Each setting is nodes:games:start_elo. Resumable: finished games in <out>/games.jsonl are kept.
"""
import argparse
import faulthandler
import concurrent.futures as cf
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chessnet.arena import parse_opts, split_opts  # noqa: E402

SF_MIN, SF_MAX = 1320, 3190
ADJ_WIN_CP, ADJ_WIN_MOVES = 800, 4        # one side >= 8 pawns by Stockfish's (full-depth) eval for 4 SF moves
ADJ_DRAW_CP, ADJ_DRAW_MOVES, ADJ_DRAW_PLY = 15, 12, 100
MAX_PLIES = 400
# Watchdogs (a game that exceeds them is adjudicated a draw, recorded as how="timeout" with its moves, and a
# traceback of every thread is dumped to stderr so a hang can be diagnosed instead of eating the job's time).
MOVE_CAP_SECS = 300.0     # one bot search (movetime cap; a search normally takes a few seconds)
SF_CAP_SECS = 120.0       # one Stockfish move
GAME_CAP_SECS = 3600.0

_W: dict = {}


def sf_pick_depth(uci_elo: int) -> int:
    """Depth at which Stockfish 19 picks its weak move for this UCI_Elo (Skill in src/search.h)."""
    e = (uci_elo - SF_MIN) / (SF_MAX - SF_MIN)
    level = min(19.0, max(0.0, ((37.2473 * e - 40.8525) * e + 22.2943) * e - 0.311438))
    return 1 + int(level)


def _init(model, stockfish, torch_threads, hash_mb, device="cpu", servers=None, counter=None, search=None):
    import torch

    from chessnet.search import DEFAULT_EVALUATOR, Evaluator, make_mcts

    mcts_kw, ev_kw, reuse = split_opts(search or {})
    ev_kw = {**DEFAULT_EVALUATOR, **ev_kw}

    torch.set_num_threads(torch_threads)
    from chessnet.evaluate import _device

    if servers:          # CPU-only worker: the network runs in the card's inference server
        from chessnet.inference_server import RemoteEvaluator, claim_server

        ev = RemoteEvaluator(claim_server(servers, counter), **ev_kw)
    else:
        ev = Evaluator.from_export(model, str(_device(device)), **ev_kw)
    _W.update(ev=ev, mcts=make_mcts(ev, **mcts_kw), reuse=reuse, stockfish=stockfish, hash_mb=hash_mb)


def _bot_move(board, nodes):
    from chessnet.search import policy_move

    if nodes == 0:
        return policy_move(_W["ev"], board)
    m = _W["mcts"]
    if not _W["reuse"]:
        m.reset()                               # stateless, like the web server
    t = time.time()
    res = m.search(board, nodes=nodes, movetime=MOVE_CAP_SECS)
    if time.time() - t >= MOVE_CAP_SECS:
        print(f"WATCHDOG: search stopped after {time.time() - t:.0f}s ({res.nodes}/{nodes} nodes) fen={board.fen()} "
              f"moves={' '.join(m_.uci() for m_ in board.move_stack)}", file=sys.stderr, flush=True)
    return res.best_move


def play(task):
    """One game. task: dict(nodes, sf_elo, opening, bot_white, id). Returns the game record."""
    import chess
    import chess.engine

    from chessnet.evaluate import OPENINGS

    sf = chess.engine.SimpleEngine.popen_uci(_W["stockfish"])   # one process per game: clean state, clean exit
    try:
        sf.configure({"Threads": 1, "Hash": _W["hash_mb"], "UCI_LimitStrength": True, "UCI_Elo": int(task["sf_elo"])})
        return _play(task, sf)
    finally:
        try:
            sf.quit()
        except Exception:
            sf.close()


def _play(task, sf):
    import chess
    import chess.engine

    from chessnet.evaluate import OPENINGS

    depth = max(sf_pick_depth(int(task["sf_elo"])), 10)
    board = chess.Board()
    for u in OPENINGS[task["opening"]].split():
        board.push_uci(u)
    bot = chess.WHITE if task["bot_white"] else chess.BLACK
    _W["mcts"].reset()                          # the worker's search object is shared by its games
    reuse = _W["reuse"] and task["nodes"] > 0
    t0, bot_time = time.time(), 0.0
    win_streak = {chess.WHITE: 0, chess.BLACK: 0}
    draw_streak = 0
    result, how = None, None
    faulthandler.dump_traceback_later(GAME_CAP_SECS, repeat=False, file=sys.stderr)
    while result is None:
        if time.time() - t0 > GAME_CAP_SECS:
            result, how = "1/2-1/2", "timeout"
            break
        out = board.outcome(claim_draw=True)
        if out is not None:
            result = "1/2-1/2" if out.winner is None else ("1-0" if out.winner else "0-1")
            how = out.termination.name.lower()
            break
        if board.ply() >= MAX_PLIES:
            result, how = "1/2-1/2", "max_plies"
            break
        if board.turn == bot:
            t = time.time()
            mv = _bot_move(board, task["nodes"])
            bot_time += time.time() - t
            board.push(mv)
            if reuse:
                _W["mcts"].advance(mv)
            continue
        r = sf.play(board, chess.engine.Limit(depth=depth, time=SF_CAP_SECS), info=chess.engine.INFO_SCORE)
        board.push(r.move)
        if reuse:
            _W["mcts"].advance(r.move)
        sc = r.info.get("score")
        if sc is None:
            continue
        cp = sc.white().score(mate_score=100000)
        for side, sign in ((chess.WHITE, 1), (chess.BLACK, -1)):
            win_streak[side] = win_streak[side] + 1 if sign * cp >= ADJ_WIN_CP else 0
            if win_streak[side] >= ADJ_WIN_MOVES:
                result, how = ("1-0" if side == chess.WHITE else "0-1"), "adjudicated_win"
        draw_streak = draw_streak + 1 if abs(cp) <= ADJ_DRAW_CP and board.ply() >= ADJ_DRAW_PLY else 0
        if result is None and draw_streak >= ADJ_DRAW_MOVES:
            result, how = "1/2-1/2", "adjudicated_draw"
    faulthandler.cancel_dump_traceback_later()
    score = 0.5 if result == "1/2-1/2" else float((result == "1-0") == task["bot_white"])
    return {**task, "result": result, "score": score, "how": how, "plies": board.ply(),
            "secs": round(time.time() - t0, 1), "bot_secs": round(bot_time, 1),
            "moves": " ".join(m.uci() for m in board.move_stack)}


# ---------------------------------------------------------------------------
# rating
# ---------------------------------------------------------------------------
def expected(r, opp):
    return 1.0 / (1.0 + 10 ** ((opp - r) / 400.0))


def mle(games, lo=0.0, hi=4500.0):
    """Rating maximising sum s*log E + (1-s)*log(1-E) over games (opp, s); 95% half-width from Fisher info.
    Returns (rating, ci95, censored) with censored 'above'/'below' when the score is 100%/0%."""
    if not games:
        return None, None, None
    tot = sum(s for _, s in games)
    if tot >= len(games):
        return float(max(o for o, _ in games)), None, "above"
    if tot <= 0:
        return float(min(o for o, _ in games)), None, "below"
    grad = lambda r: sum(s - expected(r, o) for o, s in games)   # d logL/dr * 400/ln10
    for _ in range(100):
        mid = (lo + hi) / 2
        if grad(mid) > 0:
            lo = mid
        else:
            hi = mid
    r = (lo + hi) / 2
    k = math.log(10) / 400.0
    info = sum(k * k * expected(r, o) * (1 - expected(r, o)) for o, _ in games)
    return r, 1.96 / math.sqrt(info), None


def summary(recs, nodes):
    g = [(r["sf_elo"], r["score"]) for r in recs if r["nodes"] == nodes]
    est, ci, cens = mle(g)
    w = sum(1 for _, s in g if s == 1.0)
    d = sum(1 for _, s in g if s == 0.5)
    return {"nodes": nodes, "games": len(g), "w": w, "d": d, "l": len(g) - w - d,
            "score": round(sum(s for _, s in g) / len(g), 3) if g else None,
            "mean_sf_elo": round(sum(o for o, _ in g) / len(g)) if g else None,
            "est": None if est is None else round(est), "ci95": None if ci is None else round(ci), "censored": cens}


def next_elo(recs, nodes, start):
    est, _, cens = mle([(r["sf_elo"], r["score"]) for r in recs if r["nodes"] == nodes])
    if est is None:
        e = start
    elif cens == "above":
        e = est + 200
    elif cens == "below":
        e = est - 200
    else:
        e = est
    return int(min(SF_MAX, max(SF_MIN, round(e / 25) * 25)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--stockfish", required=True)
    ap.add_argument("--settings", nargs="+", required=True, help="nodes:games:start_elo")
    ap.add_argument("--workers", type=int, default=6, help="parallel games (each also runs a 1-thread Stockfish)")
    ap.add_argument("--torch-threads", type=int, default=2)
    ap.add_argument("--device", default="cpu", help="cpu | auto | xpu | cuda | xpu:1 (the bot's network)")
    from chessnet.inference_server import add_server_args

    add_server_args(ap)
    ap.add_argument("--hash-mb", type=int, default=64)
    ap.add_argument("--search", default="", help="bot search options key=value,... (see scripts/mcts_match.py), "
                    "e.g. solver=1,draw_score=0.1,tree_reuse=1")
    ap.add_argument("--force", action="store_true", help="resume even if --search differs from <out>/config.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    search = parse_opts(a.search)

    from chessnet.evaluate import OPENINGS

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gfile = out / "games.jsonl"
    cfg = {"model": a.model, "search": search, "settings": a.settings}
    cfile = out / "config.json"
    if cfile.exists() and not a.force and json.loads(cfile.read_text()).get("search") != search:
        sys.exit(f"{cfile} has different search options; use a new --out or --force")
    cfile.write_text(json.dumps(cfg, indent=2))
    recs = [json.loads(x) for x in gfile.read_text().splitlines() if x.strip()] if gfile.exists() else []
    settings = [tuple(int(v) for v in s.split(":")) for s in a.settings]
    n_open = len(OPENINGS)

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    def write_summary():
        summ = [{**summary(recs, n), "search": search} for n, _, _ in settings]
        (out / "summary.json").write_text(json.dumps(summ, indent=2))
        return summ

    from chessnet.inference_server import make_fleet

    ctx = mp.get_context("spawn")
    fleet = make_fleet(a, [a.model], log)
    servers = [fleet.spec(i) for i in range(len(fleet.devices))] if fleet else None
    try:
        with cf.ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=_init, initargs=(
                a.model, a.stockfish, a.torch_threads, a.hash_mb, a.device, servers, ctx.Value("i", 0), search)) as pool:
            for nodes, n_games, start in settings:            # settings run one after another
                done = sum(1 for r in recs if r["nodes"] == nodes)
                issued = done
                pending = set()
                log(f"nodes={nodes}: {done}/{n_games} games already played")
                while issued < n_games or pending:
                    while issued < n_games and len(pending) < a.workers:
                        task = {"id": issued, "nodes": nodes, "sf_elo": next_elo(recs, nodes, start),
                                "opening": (issued // 2) % n_open, "bot_white": issued % 2 == 0}
                        pending.add(pool.submit(play, task))
                        issued += 1
                    fin, pending = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
                    for f in fin:
                        r = f.result()
                        recs.append(r)
                        with gfile.open("a") as fh:
                            fh.write(json.dumps(r) + "\n")
                        s = summary(recs, nodes)
                        log(f"nodes={nodes} #{s['games']}/{n_games} vs SF{r['sf_elo']} {'W' if r['bot_white'] else 'B'} "
                            f"{r['result']} ({r['how']}, {r['plies']} plies, {r['secs']:.0f}s) | "
                            f"+{s['w']}={s['d']}-{s['l']} est {s['est']} ±{s['ci95']}")
                write_summary()
    finally:
        if fleet is not None:
            fleet.stop()
    for s in write_summary():
        log(f"RESULT nodes={s['nodes']}: {s['games']} games +{s['w']}={s['d']}-{s['l']} "
            f"vs mean SF {s['mean_sf_elo']}: {s['est']} ±{s['ci95']} (CCRL 40/4 via Stockfish UCI_Elo)"
            + (f" search={s['search']}" if s["search"] else ""))


if __name__ == "__main__":
    main()
