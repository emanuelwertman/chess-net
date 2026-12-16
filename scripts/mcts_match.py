"""Head-to-head match between two engine configurations A and B at fixed nodes per move.

Use it to tune search parameters (same model, different MCTS settings) or to compare networks.  Each side is
``MODEL[:key=value,...]``; an empty MODEL (or a leading ':') means "same model as A" (for A: ``--model``).  Keys:
c_puct, c_puct_base, fpu_reduction, virtual_loss, batch_size, min_rounds (MCTS), policy_temperature (Evaluator),
the optional features (all off by default) solver (proven mates/draws), root_policy_temperature (root priors only),
c_puct_factor (scales the log growth of c_puct) and draw_score (contempt; >0 = the root player dislikes draws), and
tree_reuse (keep the side's tree across its own moves via MCTS.advance on both moves played; default off, as in the
stateless web server).  Unset keys take chessnet.search.DEFAULT_SEARCH / DEFAULT_EVALUATOR; ``--common k=v,...``
applies to both sides.  Aliases: cpuct, fpu, vl, batch, rounds, temp, reuse, root_temp, cpuct_factor, draw.

Games: game id g plays opening g//2 of the suite; even g has A white, odd g has A black (the colour-swapped twin), so
opening bias cancels.  Play is deterministic (temperature 0), hence the need for many distinct openings
(data/openings_balanced.json, built by scripts/make_openings.py; falls back to the ~20 built-in ones).  A game ends by
the rules, by adjudication (both sides' search Q agree on a win for 4 moves each; or |Q| < 0.05 for 10 moves each
after ply 100) or at --max-plies (draw).  The report is A vs B: W/D/L over games, and Elo with a 95% interval from
the pentanomial distribution of complete game pairs (fishtest-style).  Resumable: finished games are appended to
<out>/games.jsonl and the same command continues; <out>/summary.json is rewritten after every game.

Examples
    # parameter A/B on one model, 400 nodes/move, 600 games (300 openings x 2 colours), network on a PVC card
    python scripts/mcts_match.py --a models/large_pvc/export.pt --b :c_puct=2.5 --nodes 400 --games 600 \
        --device xpu --workers 8 --torch-threads 1 --out $SCRATCH/chess/mm/cpuct2.5_n400
    # two networks, defaults for the search
    python scripts/mcts_match.py --a runs/x/export.pt --b runs/y/export.pt --nodes 200 --games 400 --out data/mm/xy
    # tree reuse on for both vs off for both
    python scripts/mcts_match.py --a model.pt:reuse=1 --b :reuse=0 --nodes 800 --games 400 --out ...

Tuning recipe (one run per line; slurm/mcts_match.slurm takes the same settings from env vars, scripts/tune_search.sh
submits them all): baseline B = defaults vs A = one change, at 400 and 800 nodes:
    c_puct 1.5 / 2.5 / 3.0;  fpu_reduction 0.2 / 0.5;  policy_temperature 1.2 / 1.5;  (also tree_reuse 1).
Use the same openings for every variant (default --opening-start 0), so results are comparable (common random numbers).
Rule of thumb: the pentanomial CI half-width is about 250/sqrt(pairs) Elo for decisive-ish suites and shrinks a lot with
many draws; 300 pairs (600 games) gives roughly +-15 Elo.  Throughput (games/hour per card) is not known yet: measure
with a short run and size --games accordingly.
"""
import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chessnet.arena import EV_KEYS as _EV_KEYS, MCTS_KEYS as _MCTS_KEYS, parse_opts, split_opts  # noqa: E402,F401

DEFAULT_OPENINGS = ROOT / "data" / "openings_balanced.json"
_W: dict = {}


# ---------------------------------------------------------------------------
# side specs
# ---------------------------------------------------------------------------
def parse_side(spec: str, default_model, common: dict) -> dict:
    """'path:k=v,...' -> {'model', 'opts'} with defaults filled in (DEFAULT_SEARCH + DEFAULT_EVALUATOR + common)."""
    from chessnet.search import DEFAULT_EVALUATOR, DEFAULT_SEARCH

    path, _, opts = spec.partition(":")
    path = path.strip() or default_model
    if not path:
        raise ValueError(f"no model given in {spec!r} and no default model")
    full = {**DEFAULT_SEARCH, **DEFAULT_EVALUATOR, "tree_reuse": False, **common, **parse_opts(opts)}
    return {"model": str(path), "opts": full}


def label(side: dict, base: dict | None = None) -> str:
    """Short name: the model plus the options that differ from ``base`` (all non-default ones when None)."""
    from chessnet.search import DEFAULT_EVALUATOR, DEFAULT_SEARCH, FEATURE_DEFAULTS

    ref = base["opts"] if base else {**DEFAULT_SEARCH, **DEFAULT_EVALUATOR, "tree_reuse": False}
    get = lambda o, k: o.get(k, FEATURE_DEFAULTS.get(k))     # noqa: E731  (unset feature = its off value)
    keys = [*side["opts"], *(k for k in ref if k not in side["opts"])]
    diff = ",".join(f"{k}={get(side['opts'], k)}" for k in keys if get(ref, k) != get(side["opts"], k))
    return f"{Path(side['model']).name}" + (f":{diff}" if diff else "")


# ---------------------------------------------------------------------------
# worker
# ---------------------------------------------------------------------------
def _init(sides, nodes, device, torch_threads, openings, adj, max_plies, servers=None, counter=None, models=()):
    import torch

    from chessnet.evaluate import _device
    from chessnet.search import Evaluator

    torch.set_num_threads(torch_threads)
    evs = {}
    if servers:          # CPU-only worker: network runs in the card's inference server (model index = position)
        from chessnet.inference_server import RemoteEvaluator, claim_server

        spec = claim_server(servers, counter)
    else:
        dev = str(_device(device))
    for s in sides:  # one Evaluator per distinct (model, policy_temperature); sides sharing it share the cache
        key = (s["model"], s["opts"]["policy_temperature"])
        if key not in evs:
            evs[key] = RemoteEvaluator(spec, model=list(models).index(s["model"]), policy_temperature=key[1]) \
                if servers else Evaluator.from_export(s["model"], dev, policy_temperature=key[1])
    _W.update(sides=sides, evs=evs, nodes=nodes, openings=openings, adj=adj, max_plies=max_plies)


def play(task):
    """One game. task: dict(id, opening, a_white). Returns the game record (score is A's)."""
    import chess

    from chessnet.arena import Adjudicator, opening_board
    from chessnet.search import MCTS

    sides = _W["sides"]
    engines = []
    for s in sides:
        o = s["opts"]
        ev = _W["evs"][(s["model"], o["policy_temperature"])]
        engines.append(MCTS(ev, **split_opts(o)[0]))
    reuse = [s["opts"]["tree_reuse"] for s in sides]
    board = opening_board(_W["openings"][task["opening"]])
    a_color = chess.WHITE if task["a_white"] else chess.BLACK
    adj = Adjudicator(**_W["adj"])
    t0, secs = time.time(), [0.0, 0.0]
    result = how = None
    while result is None:
        out = board.outcome(claim_draw=True)
        if out is not None:
            result = "1/2-1/2" if out.winner is None else ("1-0" if out.winner else "0-1")
            how = out.termination.name.lower()
            break
        if board.ply() >= _W["max_plies"]:
            result, how = "1/2-1/2", "max_plies"
            break
        i = 0 if board.turn == a_color else 1       # 0 = A, 1 = B
        m = engines[i]
        if not reuse[i]:
            m.reset()
        t = time.time()
        res = m.search(board, nodes=_W["nodes"])
        secs[i] += time.time() - t
        if res.best_move is None:
            raise RuntimeError("search returned no move in a non-terminal position")
        q_white = res.q if board.turn == chess.WHITE else -res.q
        board.push(res.best_move)
        for e, r in zip(engines, reuse):            # both sides follow the game through advance()
            if r:
                e.advance(res.best_move)
        verdict = adj.update(board.ply(), q_white)
        if verdict is not None:
            result, how = verdict
    a_score = 0.5 if result == "1/2-1/2" else float((result == "1-0") == task["a_white"])
    return {**task, "result": result, "score": a_score, "how": how, "plies": board.ply(),
            "secs": round(time.time() - t0, 1), "secs_a": round(secs[0], 1), "secs_b": round(secs[1], 1),
            "moves": " ".join(mv.uci() for mv in board.move_stack[len(_W["openings"][task["opening"]].split()):]),
            "opening_line": _W["openings"][task["opening"]]}


# ---------------------------------------------------------------------------
def main(argv=None):
    from chessnet.inference_server import add_server_args, make_fleet

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--a", required=True, help="side A: MODEL[:key=value,...]")
    ap.add_argument("--b", required=True, help="side B: [MODEL][:key=value,...] (empty model = A's)")
    ap.add_argument("--model", default=None, help="default model for a side whose spec has no path")
    ap.add_argument("--common", default="", help="options applied to both sides: key=value,...")
    ap.add_argument("--nodes", type=int, default=400, help="new nodes searched per move")
    ap.add_argument("--games", type=int, default=200, help="total games (rounded up to an even number)")
    ap.add_argument("--openings", default=None, help=f"opening suite JSON (default {DEFAULT_OPENINGS.relative_to(ROOT)} "
                    "if present, else the ~20 built-in lines)")
    ap.add_argument("--opening-start", type=int, default=0, help="first opening index of the suite")
    ap.add_argument("--device", default="cpu", help="cpu | auto | xpu | cuda | xpu:1 (xpu/cuda/auto use every card)")
    ap.add_argument("--workers", type=int, default=4, help="parallel games; with a server they are CPU-bound "
                    "(about one core each), so use ~ the job's cores minus one per card")
    add_server_args(ap)
    ap.add_argument("--torch-threads", type=int, default=1)
    ap.add_argument("--max-plies", type=int, default=300)
    ap.add_argument("--resign-q", type=float, default=0.9, help="both sides' |Q| >= this ...")
    ap.add_argument("--resign-moves", type=int, default=4, help="... for this many moves each (0 = off)")
    ap.add_argument("--draw-q", type=float, default=0.05)
    ap.add_argument("--draw-moves", type=int, default=10, help="(0 = off)")
    ap.add_argument("--draw-min-ply", type=int, default=100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true", help="resume even if the settings differ from <out>/config.json")
    a = ap.parse_args(argv)

    from chessnet.arena import fmt_elo, load_openings, match_summary, pair_task

    common = parse_opts(a.common)
    side_a = parse_side(a.a, a.model, common)
    side_b = parse_side(a.b, a.model or side_a["model"], common)
    sides = [side_a, side_b]
    opath = a.openings or (str(DEFAULT_OPENINGS) if DEFAULT_OPENINGS.exists() else None)
    lines = load_openings(opath)[a.opening_start:]
    n_games = a.games + (a.games % 2)
    if n_games // 2 > len(lines):
        print(f"WARNING: {n_games // 2} pairs but only {len(lines)} openings: openings repeat (deterministic play "
              "-> duplicate games, not independent)", flush=True)
    adj = dict(resign_q=a.resign_q, resign_moves=a.resign_moves, draw_q=a.draw_q, draw_moves=a.draw_moves,
               draw_min_ply=a.draw_min_ply)
    cfg = {"a": side_a, "b": side_b, "nodes": a.nodes, "openings": opath, "opening_start": a.opening_start,
           "n_openings": len(lines), "max_plies": a.max_plies, "adjudication": adj}

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfile, gfile = out / "config.json", out / "games.jsonl"
    if cfile.exists() and not a.force:
        old = json.loads(cfile.read_text())
        if {k: v for k, v in old.items() if k != "games"} != json.loads(json.dumps(cfg)):
            sys.exit(f"{cfile} differs from the requested settings; use a new --out or --force")
    cfile.write_text(json.dumps(cfg, indent=2))
    recs = [json.loads(x) for x in gfile.read_text().splitlines() if x.strip()] if gfile.exists() else []
    done_ids = {r["id"] for r in recs}
    name_a, name_b = label(side_a), label(side_b, side_a)

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    def write_summary():
        s = match_summary(recs)
        s.update(a=side_a, b=side_b, label_a=name_a, label_b=name_b, nodes=a.nodes, target_games=n_games)
        (out / "summary.json").write_text(json.dumps(s, indent=2))
        return s

    todo = [pair_task(g, len(lines)) for g in range(n_games) if g not in done_ids]
    log(f"A = {name_a}  vs  B = {name_b} nodes={a.nodes}  {len(recs)}/{n_games} games done, "
        f"{len(lines)} openings")
    ctx = mp.get_context("spawn")
    models = list(dict.fromkeys(s["model"] for s in sides))
    fleet = make_fleet(a, models, log) if todo else None
    servers = [fleet.spec(i) for i in range(len(fleet.devices))] if fleet else None
    pool = cf.ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=_init, initargs=(
        sides, a.nodes, a.device, a.torch_threads, lines, adj, a.max_plies, servers, ctx.Value("i", 0), models))

    def _term(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _term)       # `timeout` in the Slurm script: stop cleanly, summary is on disk
    try:
        pending, it = set(), iter(todo)
        for t in it:
            pending.add(pool.submit(play, t))
            if len(pending) >= a.workers:
                break
        while pending:
            fin, pending = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for f in fin:
                r = f.result()
                recs.append(r)
                with gfile.open("a") as fh:
                    fh.write(json.dumps(r) + "\n")
                nxt = next(it, None)
                if nxt is not None:
                    pending.add(pool.submit(play, nxt))
                s = write_summary()
                log(f"#{s['games']}/{n_games} g{r['id']} A-{'white' if r['a_white'] else 'black'} {r['result']} "
                    f"({r['how']}, {r['plies']} plies, {r['secs']:.0f}s) | +{s['w']}={s['d']}-{s['l']} "
                    f"pairs {s['counts']} Elo(A-B) {fmt_elo(s)}")
    except KeyboardInterrupt:
        log("interrupted; partial results kept (rerun the same command to resume)")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        for p in list((getattr(pool, "_processes", None) or {}).values()):
            p.terminate()
        if fleet is not None:
            fleet.stop()
    s = write_summary()
    los = "n/a" if s["los"] is None else f"{100 * s['los']:.1f}%"
    log(f"RESULT A={name_a} vs B={name_b}: {s['games']} games +{s['w']}={s['d']}-{s['l']} (A), "
        f"score {s['game_score'] if s['game_score'] is None else round(s['game_score'], 4)}, pairs LL/LD/DD+WL/WD/WW "
        f"{s['counts']}, Elo(A-B) {fmt_elo(s)} [95%], LOS {los}")


if __name__ == "__main__":
    main()
