"""Build the reproducible balanced opening suite used by scripts/mcts_match.py.

Lines of 6-10 plies are sampled from the network's policy (moves with prior < 3% dropped), deduplicated by final
position, and kept when the network's value of the final position is within +-0.15 (balanced).  Seeded, so the same
model + seed gives the same file.

    python scripts/make_openings.py --model models/large_pvc/export.pt --n 5000 --out data/openings_balanced.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--min-plies", type=int, default=6)
    ap.add_argument("--max-plies", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--min-prior", type=float, default=0.03)
    ap.add_argument("--max-abs-value", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default="data/openings_balanced.json")
    a = ap.parse_args()

    import torch

    from chessnet.arena import generate_openings
    from chessnet.evaluate import _device
    from chessnet.search import Evaluator

    if a.threads:
        torch.set_num_threads(a.threads)
    ev = Evaluator.from_export(a.model, str(_device(a.device)))
    t0 = time.time()
    lines = generate_openings(ev, a.n, (a.min_plies, a.max_plies), a.temperature, a.min_prior, a.max_abs_value,
                              a.seed, log=lambda m: print(f"[{time.time() - t0:.0f}s] {m}", flush=True))
    meta = {"model": Path(a.model).name, "n": len(lines), "plies": [a.min_plies, a.max_plies],
            "temperature": a.temperature, "min_prior": a.min_prior, "max_abs_value": a.max_abs_value, "seed": a.seed}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"meta": meta, "openings": lines}, indent=0) + "\n")
    print(f"wrote {len(lines)} openings to {a.out}")


if __name__ == "__main__":
    main()
