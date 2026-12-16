"""Tune workers x games for the inference server: aggregate MCTS nodes/s (real lockstep self-play) per card.

For every (W workers, G games in flight per worker) pair this runs chessnet.selfplay for --seconds against ONE
inference server per card (started and compiled once, reused for the whole sweep) and prints a table:
nodes/s and positions evaluated/s (aggregate over all workers), mean merged batch the server saw, server busy %,
and the plain self-play numbers.  A pair is good when nodes/s is highest; if "busy" is ~100% the card is the limit
(more workers do not help), if it is low the CPUs/Python tree work are (add workers or games, check the core count).
Self-play shards written during the bench are thrown away (use --keep to look at them).

    python scripts/serve_bench.py --model $SCRATCH/chess/runs/large_pvc/export.pt --device xpu:0 \
        --workers 8,16,24 --games 4,8,16 --seconds 90
    python scripts/serve_bench.py --model export.pt --device xpu:0 --workers 8 --games 8 --no-server   # old way

``--device xpu`` benchmarks every visible card at once (W workers per card).  ``--no-server`` runs the old layout
(each worker owns an Evaluator on the card) for comparison.
"""
import argparse
import dataclasses
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def ints(s):
    return [int(x) for x in s.replace(",", " ").split()]


def main(argv=None):
    from chessnet import selfplay as sp
    from chessnet.inference_server import add_server_args, make_fleet

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="xpu:0", help="xpu:0 | xpu (all cards) | cuda:0 | cpu")
    ap.add_argument("--workers", default="16", help="workers per card; comma separated list = sweep")
    ap.add_argument("--games", default="8", help="games in flight per worker; comma separated list = sweep")
    ap.add_argument("--seconds", type=float, default=90.0, help="run time of each combination")
    ap.add_argument("--no-server", action="store_true", help="old layout: every worker owns an Evaluator")
    ap.add_argument("--full-nodes", type=int, default=800)
    ap.add_argument("--fast-nodes", type=int, default=100)
    ap.add_argument("--p-full", type=float, default=0.25)
    ap.add_argument("--tree-batch", type=int, default=4)
    ap.add_argument("--out", default=None, help="work dir (default: a temp dir, removed at the end)")
    ap.add_argument("--keep", action="store_true")
    add_server_args(ap)
    a = ap.parse_args(argv)
    if a.no_server:
        a.server = "off"

    out = Path(a.out or tempfile.mkdtemp(prefix="serve_bench_"))
    devices = sp.resolve_devices(a.device)
    fleet = make_fleet(a, [a.model], lambda m: print(f"[bench] {m}", flush=True))
    rows = []
    try:
        for w in ints(a.workers):
            for g in ints(a.games):
                tag = f"w{w}_g{g}"
                s0 = [fleet.stats(i) for i in range(len(devices))] if fleet else None
                cfg = sp.SelfPlayConfig(
                    model=a.model, device=devices[0], devices=" ".join(devices), procs_per_device=w,
                    out_dir=str(out / tag), prefix="b", games_in_flight=g, tree_batch=a.tree_batch,
                    full_nodes=a.full_nodes, fast_nodes=a.fast_nodes, p_full=a.p_full, deadline=time.time() + a.seconds,
                    drain_seconds=2.0, use_server="off" if fleet is None else "on", save_games=False,
                    val_fraction=0.0, stats_every=1e9, seed=1000 * w + g)
                t0 = time.time()
                rc = sp.launch(cfg, fleet=fleet)
                wall = time.time() - t0
                try:
                    tot = json.load(open(out / tag / "stats_total.json"))
                except OSError:
                    tot = {}
                row = dict(workers=w, games=g, rc=rc, wall=wall, nodes_s=tot.get("nodes_per_s", 0.0),
                           pos_s=tot.get("positions_per_s", 0.0), games_done=tot.get("games", 0),
                           worker_batch=tot.get("mean_net_batch", 0.0))
                if fleet:
                    s1 = [fleet.stats(i) for i in range(len(devices))]
                    dn = sum(b["positions"] - x["positions"] for b, x in zip(s1, s0))
                    db = sum(b["batches"] - x["batches"] for b, x in zip(s1, s0))
                    busy = sum(b["busy_s"] - x["busy_s"] for b, x in zip(s1, s0))
                    fwd = sum(b["fwd_s"] - x["fwd_s"] for b, x in zip(s1, s0))
                    row.update(evals_s=dn / wall, merged=dn / max(db, 1), busy=100 * busy / (wall * len(devices)),
                               gpu=100 * fwd / (wall * len(devices)))
                rows.append(row)
                print(f"[bench] {tag}: " + json.dumps({k: round(v, 1) if isinstance(v, float) else v
                                                       for k, v in row.items()}), flush=True)
    finally:
        if fleet is not None:
            fleet.stop()
        if not (a.keep or a.out):
            shutil.rmtree(out, ignore_errors=True)
    print(f"\n{len(devices)} card(s) {'with inference server' if fleet else 'WITHOUT server (1 Evaluator per worker)'}; "
          f"nodes/s and evals/s are totals over all cards")
    print(f"{'workers':>8}{'games':>6}{'nodes/s':>10}{'evals/s':>10}{'merged':>8}{'busy%':>7}{'fwd%':>6}{'games/h':>9}")
    for r in rows:
        print(f"{r['workers']:>8}{r['games']:>6}{r['nodes_s']:>10.0f}{r.get('evals_s', 0):>10.0f}"
              f"{r.get('merged', r['worker_batch']):>8.0f}{r.get('busy', 0):>7.0f}{r.get('gpu', 0):>6.0f}"
              f"{r['games_done'] / max(r['wall'], 1) * 3600:>9.0f}")
    best = max(rows, key=lambda r: r["nodes_s"])
    print(f"best: workers={best['workers']} games={best['games']} -> {best['nodes_s']:.0f} nodes/s")


if __name__ == "__main__":
    main()
