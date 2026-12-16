"""Merge Stockfish-match ratings (scripts/sf_match.py games) into models/elo.json as an "engine" field per node count.

    python scripts/sf_to_elo.py --games data/sfmatch_aces/all_games.json --key large_pvc/export.pt

Each node entry gets
    "engine": {"elo", "ci95", "games", "w", "d", "l", "fide", "fide_range", "method", "date"}
where elo is the MLE rating on Stockfish's UCI_Elo scale (CCRL 40/4) and fide = elo + FIDE_OFFSET is a rough FIDE
estimate. The offset is a judgement call, not a measurement: CCRL and FIDE roughly coincide near the top, the
independent human-move-quality estimate (chessnet.gamerating) agrees within ~100, and humans at classical time
controls exploit long-term engine weaknesses that Stockfish's randomised weak mode does not, so shade down a little.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sf_match import summary  # noqa: E402

FIDE_OFFSET = -60
FIDE_RANGE = 125      # +/- uncertainty of the FIDE translation (dominates the match CI)


def load_games(paths):
    recs = []
    for p in paths:
        p = Path(p)
        if p.suffix == ".jsonl":
            recs += [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        else:
            recs += json.loads(p.read_text())
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="+", required=True, help="games .json (list) or .jsonl files")
    ap.add_argument("--key", required=True, help="model key in elo.json, e.g. large_pvc/export.pt")
    ap.add_argument("--elo-file", default="models/elo.json")
    a = ap.parse_args()

    recs = load_games(a.games)
    f = Path(a.elo_file)
    doc = json.loads(f.read_text()) if f.exists() else {"models": {}}
    entry = doc.setdefault("models", {}).setdefault(a.key, {})
    nodes = entry.setdefault("nodes", {})
    for n in sorted({r["nodes"] for r in recs}):
        s = summary(recs, n)
        if s["est"] is None or s["censored"]:
            continue
        nodes.setdefault(str(n), {})["engine"] = {
            "elo": s["est"], "ci95": s["ci95"], "games": s["games"], "w": s["w"], "d": s["d"], "l": s["l"],
            "fide": s["est"] + FIDE_OFFSET, "fide_range": FIDE_RANGE,
            "method": "stockfish19-uci-elo-mle", "date": time.strftime("%Y-%m-%d")}
        print(f"nodes={n}: {s['games']} games +{s['w']}={s['d']}-{s['l']} -> Elo {s['est']} ±{s['ci95']}, "
              f"FIDE ~{s['est'] + FIDE_OFFSET} ±{FIDE_RANGE}")
    f.write_text(json.dumps(doc, indent=2) + "\n")


if __name__ == "__main__":
    main()
