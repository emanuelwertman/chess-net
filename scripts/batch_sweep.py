"""Puzzle Elo of one model for several (nodes, MCTS batch size) settings: how much does the virtual-loss batch
cost in strength at a fixed node budget?  Usage:
    python scripts/batch_sweep.py --model m.pt --sample puzzles.csv --runs 200:8 200:16 800:32 ..."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chessnet.elo import fit_rating, load_sample, solve_all  # noqa: E402
from chessnet.evaluate import _device  # noqa: E402
from chessnet.search import Evaluator  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--sample", required=True)
ap.add_argument("--runs", nargs="+", required=True, help="nodes:batch pairs")
ap.add_argument("--device", default="auto")
ap.add_argument("--out", default=None, help="append JSON lines here")
a = ap.parse_args()
rows = load_sample(None, sample_file=a.sample)
ev = Evaluator.from_export(a.model, str(_device(a.device)))
for run in a.runs:
    nodes, bs = map(int, run.split(":"))
    ev.clear_cache()
    r, s, secs = solve_all(ev, rows, nodes, bs, progress=False)
    f = fit_rating(r, s)
    rec = {"nodes": nodes, "batch": bs, "elo": round(f["elo"], 1), "ci95": round(f["ci95_high"] - f["elo"], 1),
           "solve_rate": round(f["solve_rate"], 4), "secs": round(secs, 1), "s_per_puzzle": round(secs / len(r), 3)}
    print(json.dumps(rec), flush=True)
    if a.out:
        with open(a.out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
