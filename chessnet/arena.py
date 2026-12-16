"""Helpers for head-to-head engine matches (scripts/mcts_match.py): Elo / pentanomial statistics, opening suites
and game adjudication.  No torch needed except in ``generate_openings``.

Paired design: game ``g`` plays opening ``g // 2``; the two games of a pair have the colours swapped (``a_white`` is
true for even ``g``).  Because play is deterministic, the opening is the only source of variance, so the unit of
statistics is the *pair* (pentanomial model, as in fishtest), not the game.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import chess
import chess.polyglot
import numpy as np

# ---------------------------------------------------------------------------
# search option specs ("c_puct=2.5,solver=1,reuse=1"), shared by scripts/mcts_match.py and scripts/sf_match.py
# ---------------------------------------------------------------------------
def _bool(v: str) -> bool:
    if v.lower() in ("1", "true", "yes", "on"):
        return True
    if v.lower() in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"bad boolean {v!r}")


def _opt_float(v: str):
    return None if v.lower() in ("none", "off", "") else float(v)


SEARCH_ALIASES = {"cpuct": "c_puct", "fpu": "fpu_reduction", "vl": "virtual_loss", "batch": "batch_size",
                  "rounds": "min_rounds", "temp": "policy_temperature", "policy_temp": "policy_temperature",
                  "reuse": "tree_reuse", "root_temp": "root_policy_temperature", "rpt": "root_policy_temperature",
                  "cpuct_factor": "c_puct_factor", "draw": "draw_score", "contempt": "draw_score"}
MCTS_KEYS = {"c_puct": float, "c_puct_base": float, "fpu_reduction": float, "virtual_loss": float,
             "batch_size": int, "min_rounds": int, "solver": _bool, "root_policy_temperature": _opt_float,
             "c_puct_factor": float, "draw_score": float}
EV_KEYS = {"policy_temperature": float}


def parse_opts(text: str) -> dict:
    """'c_puct=2.0,reuse=1' -> {'c_puct': 2.0, 'tree_reuse': True} (validated, aliases resolved)."""
    out = {}
    for item in filter(None, (t.strip() for t in text.split(","))):
        if "=" not in item:
            raise ValueError(f"expected key=value, got {item!r}")
        k, v = (x.strip() for x in item.split("=", 1))
        k = SEARCH_ALIASES.get(k, k)
        if k == "tree_reuse":
            out[k] = _bool(v)
        elif k in MCTS_KEYS or k in EV_KEYS:
            out[k] = {**MCTS_KEYS, **EV_KEYS}[k](v)
        else:
            raise ValueError(f"unknown search option {k!r} (known: {sorted([*MCTS_KEYS, *EV_KEYS, 'tree_reuse'])})")
    return out


def split_opts(opts: dict):
    """Full option dict -> (MCTS kwargs, Evaluator kwargs, tree_reuse)."""
    return ({k: v for k, v in opts.items() if k in MCTS_KEYS}, {k: v for k, v in opts.items() if k in EV_KEYS},
            bool(opts.get("tree_reuse", False)))


# ---------------------------------------------------------------------------
# Elo statistics
# ---------------------------------------------------------------------------
PENTA_SCORES = (0.0, 0.5, 1.0, 1.5, 2.0)   # a pair's total score for A, categories LL, LD, DD/WL, WD, WW


def elo_from_score(s: float) -> float:
    """Logistic Elo difference for an expected score s in (0,1); +-inf at the ends."""
    if s <= 0.0:
        return -math.inf
    if s >= 1.0:
        return math.inf
    return -400.0 * math.log10(1.0 / s - 1.0)


def score_from_elo(d: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-d / 400.0))


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def pair_scores(records) -> list:
    """Complete pairs from game records (dicts with ``id`` and ``score`` = A's score) -> [A's pair score, ...],
    ordered by pair index.  A pair is complete when both games ``2k`` and ``2k+1`` are present."""
    by_id = {r["id"]: r["score"] for r in records}
    return [by_id[2 * k] + by_id[2 * k + 1] for k in sorted({i // 2 for i in by_id})
            if 2 * k in by_id and 2 * k + 1 in by_id]


def pentanomial_counts(pair_score_list) -> list:
    """Counts of pair scores (0, .5, 1, 1.5, 2)."""
    c = [0] * 5
    for s in pair_score_list:
        c[int(round(s * 2))] += 1
    return c


def pentanomial_stats(counts, z: float = 1.959964) -> dict:
    """Elo difference of A vs B with a 95% CI from pentanomial counts [LL, LD, DD+WL, WD, WW] (of A).

    Per-game score mean mu = sum(p_i x_i), x_i = pair score / 2; the variance of the pair's mean score is
    estimated from the empirical distribution, se = sqrt(var / n_pairs).  The CI is mu +- z*se mapped through the
    logistic curve.  ``los`` = P(A stronger) from the normal approximation.  Returns elo=None below 2 pairs."""
    n = int(sum(counts))
    out = {"pairs": n, "counts": [int(x) for x in counts], "elo": None, "ci95": None, "lo": None, "hi": None,
           "los": None, "score": None, "se_score": None}
    if n == 0:
        return out
    p = np.asarray(counts, dtype=np.float64) / n
    x = np.asarray(PENTA_SCORES) / 2.0
    mu = float((p * x).sum())
    var = float((p * (x - mu) ** 2).sum())
    out["score"] = mu
    if n < 2:
        return out
    se = math.sqrt(var / n)
    out["se_score"] = se
    out["elo"] = elo_from_score(mu)
    out["lo"], out["hi"] = elo_from_score(mu - z * se), elo_from_score(mu + z * se)
    out["ci95"] = (out["hi"] - out["lo"]) / 2.0 if math.isfinite(out["lo"] + out["hi"]) else None
    out["los"] = (1.0 if mu > 0.5 else 0.5 if mu == 0.5 else 0.0) if se == 0 else _phi((mu - 0.5) / se)
    return out


def match_summary(records) -> dict:
    """W/D/L (of A) over all games plus the pentanomial Elo over complete pairs."""
    w = sum(1 for r in records if r["score"] == 1.0)
    d = sum(1 for r in records if r["score"] == 0.5)
    n = len(records)
    pc = pentanomial_counts(pair_scores(records))
    st = pentanomial_stats(pc)
    st.update(games=n, w=w, d=d, l=n - w - d, game_score=(sum(r["score"] for r in records) / n) if n else None,
              draw_ratio=d / n if n else None)
    return st


def fmt_elo(st) -> str:
    if st["elo"] is None:
        return "n/a"
    e = f"{st['elo']:+.1f}"
    return e + (f" +- {st['ci95']:.1f}" if st["ci95"] is not None else " (CI unbounded)")


# ---------------------------------------------------------------------------
# Openings
# ---------------------------------------------------------------------------
def pair_task(g: int, n_openings: int) -> dict:
    """Task for game id ``g``: opening ``g // 2`` (wrapping), A white on even ids."""
    return {"id": g, "opening": (g // 2) % n_openings, "a_white": g % 2 == 0}


def load_openings(path=None) -> list:
    """Opening lines (space-separated UCI) from a JSON file ({"openings": [...]} or a bare list); with no path the
    built-in ``evaluate.OPENINGS`` (only ~20, too few for big matches)."""
    if path is None:
        from .evaluate import OPENINGS
        return list(OPENINGS)
    d = json.loads(Path(path).read_text())
    lines = d["openings"] if isinstance(d, dict) else d
    return [l if isinstance(l, str) else " ".join(l) for l in lines]


def opening_board(line: str, start_fen=None) -> chess.Board:
    b = chess.Board(start_fen) if start_fen else chess.Board()
    for u in line.split():
        b.push_uci(u)
    return b


def generate_openings(evaluator, n: int, plies=(6, 10), temperature: float = 1.0, min_prior: float = 0.03,
                      max_abs_value: float = 0.15, seed: int = 0, batch: int = 256, max_rounds: int = 50,
                      log=None) -> list:
    """Reproducible balanced opening suite.  Lines of ``plies`` (inclusive range) plies are sampled from the
    policy (moves with prior < ``min_prior`` dropped, probabilities ^ 1/temperature), deduplicated by final
    position, and kept only if the network's value of the final position is within +-``max_abs_value``.
    Deterministic given the model and seed (up to float noise).  Returns lines as UCI strings, in random order."""
    rng = np.random.default_rng(seed)
    seen, out = set(), []
    for rnd in range(max_rounds):
        if len(out) >= n:
            break
        m = max(batch, int((n - len(out)) * 2.5))
        boards = [chess.Board() for _ in range(m)]
        target = rng.integers(plies[0], plies[1] + 1, size=m)
        for ply in range(int(plies[1])):
            act = [i for i in range(m) if boards[i] is not None and len(boards[i].move_stack) < target[i]]
            if not act:
                break
            for s in range(0, len(act), batch):
                ids = act[s:s + batch]
                res = evaluator.evaluate([boards[i] for i in ids])
                for i, (moves, pri, _v) in zip(ids, res):
                    if not moves:
                        boards[i] = None
                        continue
                    w = np.where(pri >= min_prior, pri, 0.0).astype(np.float64)
                    if w.sum() <= 0:
                        w = pri.astype(np.float64)
                    w = w ** (1.0 / temperature)
                    boards[i].push(moves[int(rng.choice(len(moves), p=w / w.sum()))])
        fin = [b for b in boards if b is not None and b.outcome(claim_draw=True) is None]
        for s in range(0, len(fin), batch):
            chunk = fin[s:s + batch]
            for b, (_m, _p, v) in zip(chunk, evaluator.evaluate(chunk)):
                key = (chess.polyglot.zobrist_hash(b), b.halfmove_clock)
                if key in seen or abs(v) > max_abs_value:
                    continue
                seen.add(key)
                out.append(" ".join(mv.uci() for mv in b.move_stack))
        if log:
            log(f"round {rnd}: {len(out)}/{n} openings")
    out = out[:n]
    perm = rng.permutation(len(out))
    return [out[i] for i in perm]


# ---------------------------------------------------------------------------
# Adjudication
# ---------------------------------------------------------------------------
class Adjudicator:
    """Ends a game from the two searches' root values.  ``update(ply, q_white)`` takes the mover's search Q
    converted to White's point of view and returns None or (result, how).

    * resign: the last ``2*resign_moves`` plies (both sides) all have |Q| >= resign_q with the same sign, i.e. both
      engines agree that one side is winning;
    * draw: ply >= draw_min_ply and the last ``2*draw_moves`` plies all have |Q| <= draw_q."""

    def __init__(self, resign_q=0.9, resign_moves=4, draw_q=0.05, draw_moves=10, draw_min_ply=100):
        self.rq, self.rn = resign_q, 2 * resign_moves
        self.dq, self.dn, self.dply = draw_q, 2 * draw_moves, draw_min_ply
        self.hist: list = []

    def update(self, ply: int, q_white: float):
        self.hist.append(q_white)
        h = self.hist
        if self.rn and len(h) >= self.rn:
            t = h[-self.rn:]
            if all(q >= self.rq for q in t):
                return "1-0", "adjudicated_win"
            if all(q <= -self.rq for q in t):
                return "0-1", "adjudicated_win"
        if self.dn and ply >= self.dply and len(h) >= self.dn and all(abs(q) <= self.dq for q in h[-self.dn:]):
            return "1/2-1/2", "adjudicated_draw"
        return None
