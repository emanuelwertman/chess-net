"""AlphaZero-style self-play data generator (lockstep multi-game MCTS).

One process plays ``games_in_flight`` games at once. Each round every game collects a few leaves
(``tree_batch``, small, so virtual-loss batching does not flatten the search; see MCTS.min_rounds) and ALL
games' leaves are evaluated in ONE network call (``Evaluator.evaluate`` dedupes and caches), then
backed up. The tree logic (PUCT, FPU, virtual loss, value signs) is a line-for-line copy of
``search.MCTS``; ``tests/test_selfplay.py`` checks that one tree gives the same visit counts as ``MCTS``.

Conventions (identical to the shard writers in ``chessnet/prepare``)
* ``bb``/``meta``/``move`` are in side-to-move (STM) perspective (``encode_board``, ``move_to_index``).
* ``result``: final game result from the STM of that position (1 win, 0 draw, -1 loss, -128 unknown).
* ``q``: search root value (mean backed-up value incl. the network value) from the STM of that position,
  in [-1, 1]. ``data.make_targets`` blends it with ``result`` via ``train.result_weight``.
* Policy target: the root move with the most visits (the shard format stores one move).

Exploration: Dirichlet noise at the root, the played move sampled from visit counts (temperature 1) for the
first ``temp_plies`` plies, short random openings drawn from the raw policy (or ``--openings`` FILE).
Playout-cap randomisation: with probability ``p_full`` a move gets ``full_nodes`` and is recorded, otherwise
``fast_nodes`` and it is not. Resignation (searched root q <= resign_q for ``resign_moves`` consecutive own
moves) and dead-draw adjudication are disabled in ``no_resign_frac`` of the games; those games record how
often the adjudication would have been wrong (false-resign rate).

Run one process:  python -m chessnet.selfplay --model export.pt --device xpu:0 --out-dir DIR --max-hours 1
Run a node:       python -m chessnet.selfplay --model export.pt --devices auto --procs-per-device 20 --games-in-flight 8 \
                      --out-dir DIR
The launcher starts ONE inference server per card (chessnet/inference_server.py: bf16 + torch.compile, merges the
requests of all workers of that card into big batches) and ``--procs-per-device`` CPU-only workers per card that talk
to it (``--use-server auto``: on for xpu/cuda; ``off`` = old behaviour, every worker owns an Evaluator on the card).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass

import chess
import numpy as np
import torch

from . import device as dv
from .encoding import encode_board, move_to_index
from .search import Evaluator, Node, terminal_value
from .shards import ShardWriter

OPEN, SEARCH = 0, 1
UNKNOWN = -128


@dataclass
class SelfPlayConfig:
    model: str = ""                  # export.pt
    device: str = "auto"
    devices: str = ""                # launcher: "auto" or "xpu:0 xpu:1 ..." (comma/space separated)
    procs_per_device: int = 0        # launcher mode when > 0
    use_server: str = "auto"         # launcher: auto (on for xpu/cuda) | on | off  (one inference server per card)
    server: str = ""                 # worker: connection string of its card's inference server (set by the launcher)
    server_batch: int = 2048         # launcher: max positions merged into one forward
    server_buckets: str = ""         # launcher: padded batch sizes, comma separated (default: 64..2048 on cards)
    server_compile: str = "auto"     # launcher: auto (on for xpu/cuda) | on | off  (torch.compile of the server net)
    out_dir: str = "selfplay_out"
    prefix: str = "sp"               # shard / stats file prefix (launcher appends the process index)
    seed: int = 0
    # concurrency
    games_in_flight: int = 64
    tree_batch: int = 4              # leaves per tree per round
    cache_size: int = 50_000
    torch_threads: int = 1
    # search
    full_nodes: int = 800
    fast_nodes: int = 100
    p_full: float = 0.25
    c_puct: float = 2.0
    c_puct_base: float = 19652.0
    fpu_reduction: float = 0.3
    virtual_loss: float = 1.0
    policy_temp: float = 1.0
    # exploration
    dirichlet_alpha: float = 0.3
    dirichlet_eps: float = 0.25
    temp_plies: int = 20
    temperature: float = 1.0
    # openings
    open_min_plies: int = 2
    open_max_plies: int = 8
    open_temp: float = 1.0
    open_min_prior: float = 0.01
    openings: str = ""               # file: one opening per line, a FEN or space-separated UCI moves
    # adjudication
    resign_q: float = -0.95
    resign_moves: int = 5
    resign_min_ply: int = 20
    no_resign_frac: float = 0.1
    draw_ply: int = 120
    draw_q: float = 0.05
    draw_moves: int = 10
    max_plies: int = 400             # result becomes "unknown" (value from q only)
    # output
    shard_size: int = 100_000
    val_fraction: float = 0.01
    save_games: bool = True
    flush_minutes: float = 10.0
    stats_every: float = 30.0
    # limits
    max_games: int = 0               # 0 = unlimited
    max_positions: int = 0
    max_hours: float = 0.0
    deadline: float = 0.0            # absolute unix time at which to stop starting games
    drain_seconds: float = 60.0      # after a stop, wait this long for games in flight; the rest are written
                                     # with result unknown (policy target and q are still valid)


# ---------------------------------------------------------------------------------------------------------
# One search tree (copy of MCTS selection/backup with the evaluator call split out)
# ---------------------------------------------------------------------------------------------------------
class LockstepTree:
    def __init__(self, c_puct=2.0, c_puct_base=19652.0, fpu_reduction=0.3, virtual_loss=1.0):
        self.c_puct, self.c_puct_base = c_puct, c_puct_base
        self.fpu_reduction, self.virtual_loss = fpu_reduction, virtual_loss
        self.root: Node | None = None

    def _select(self, node: Node) -> int:
        N = node.N
        n = node.nsum
        c = self.c_puct + math.log((n + self.c_puct_base + 1.0) / self.c_puct_base)
        parent_q = (node.v0 + node.wsum) / (1.0 + n)
        fpu_q = parent_q - self.fpu_reduction * math.sqrt(node.visp)
        q = np.where(N > 0, node.W / np.maximum(N, 1e-9), fpu_q)
        score = q + (c * math.sqrt(n if n > 1.0 else 1.0)) * node.P / (1.0 + N)
        return int(score.argmax())

    def _backup(self, path, v):
        vl = self.virtual_loss
        dn = 1.0 - vl
        val = -v
        for node, i in reversed(path):
            dw = val + vl
            node.N[i] += dn
            node.W[i] += dw
            node.nsum += dn
            node.wsum += dw
            val = -val

    def collect(self, board: chess.Board, k: int) -> list:
        """Run ``k`` selections from the root (pushing/popping on ``board``, which keeps the game history).
        Terminal leaves are backed up at once; returns the list of ``[node, board copy, [paths]]`` leaves that
        still need a network evaluation (pass the results to ``apply``)."""
        root = self.root
        vl = self.virtual_loss
        leaves: list = []
        push, pop = board.push, board.pop
        for _ in range(k):
            node = root
            path = []
            while True:
                i = self._select(node)
                if node.N[i] == 0:
                    node.visp += float(node.P[i])
                node.N[i] += vl
                node.W[i] -= vl
                node.nsum += vl
                node.wsum -= vl
                path.append((node, i))
                push(node.moves[i])
                child = node.children[i]
                if child is None:
                    child = Node()
                    node.children[i] = child
                    child.term = terminal_value(board)
                if child.moves is None:
                    break
                node = child
            if child.term is not None:
                self._backup(path, child.term)
            elif child.pend is None:
                child.pend = len(leaves)
                leaves.append([child, board.copy(stack=False), [path]])
            else:
                leaves[child.pend][2].append(path)
            for _ in path:
                pop()
        return leaves

    def apply(self, leaves: list, results) -> None:
        for (child, _b, paths), (moves, pri, v) in zip(leaves, results):
            child.expand(moves, pri, v)
            child.pend = None
            for path in paths:
                self._backup(path, v)

    def best_index(self, root: Node) -> int:
        """Most visited move (ties: higher Q); a move that mates always wins (as MCTS._best_index)."""
        N = root.N
        for i, ch in enumerate(root.children):
            if ch is not None and ch.term == -1.0:
                return i
        top = N.max()
        if top <= 0:
            return int(root.P.argmax())
        q = np.where(N > 0, root.W / np.maximum(N, 1e-9), -2.0)
        cand = np.flatnonzero(N >= top - 1e-9)
        return int(cand[q[cand].argmax()])

    def advance(self, i: int) -> None:
        """Re-root on child ``i`` if it is expanded, else drop the tree."""
        ch = self.root.children[i]
        self.root = ch if (ch is not None and ch.moves is not None) else None

    @staticmethod
    def root_value(root: Node) -> float:
        """Mean value of the root from its STM's view (network value counts as one visit)."""
        return float(min(1.0, max(-1.0, (root.v0 + root.wsum) / (1.0 + root.nsum))))


# ---------------------------------------------------------------------------------------------------------
class Game:
    __slots__ = ("gid", "board", "rng", "tree", "phase", "open_left", "start_fen", "moves", "samples",
                 "resign_enabled", "is_val", "started", "full", "target", "min_new", "sims_new",
                 "low", "flat", "would_resign", "would_draw", "n_full", "result_white", "term", "t0", "n_open")

    def __init__(self, gid, board, rng, tree, open_left, resign_enabled, is_val):
        self.gid, self.board, self.rng, self.tree = gid, board, rng, tree
        self.phase = OPEN if open_left > 0 else SEARCH
        self.open_left = open_left
        self.start_fen = None
        self.n_open = open_left  # plies played before the first search (random or from the openings file)
        self.moves: list[str] = []
        self.samples: list = []  # (bb, meta, move_idx, q, white_to_move)
        self.resign_enabled, self.is_val = resign_enabled, is_val
        self.started = False     # root noise / budget set for the current move
        self.full = False
        self.target = self.min_new = self.sims_new = 0
        self.low = {chess.WHITE: 0, chess.BLACK: 0}  # consecutive moves with q <= resign_q, per side
        self.flat = 0            # consecutive searched moves with |q| <= draw_q
        self.would_resign = None  # side that would have resigned (no-resign games)
        self.would_draw = False
        self.n_full = 0
        self.result_white = None
        self.term = ""
        self.t0 = time.time()


def load_openings(path: str) -> list:
    """File lines: a FEN (contains '/') or space-separated UCI moves from the start position."""
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "/" in line:
                out.append(("fen", line))
            else:
                out.append(("moves", line.split()))
    if not out:
        raise ValueError(f"no openings in {path}")
    return out


class SelfPlay:
    def __init__(self, cfg: SelfPlayConfig, evaluator: Evaluator, log=print):
        self.cfg = cfg
        self.ev = evaluator
        self.log = log
        self.openings = load_openings(cfg.openings) if cfg.openings else None
        self.games: list[Game] = []
        self.next_gid = 0
        self.accepting = True
        self.stop_reason = ""
        self.t_start = time.time()
        self.stop_requested = False
        run_tag = time.strftime("%m%d%H%M%S")
        self.tag = f"{cfg.prefix}_{run_tag}"
        os.makedirs(cfg.out_dir, exist_ok=True)
        self.writer = ShardWriter(os.path.join(cfg.out_dir, "train"), self.tag, cfg.shard_size, True, cfg.seed)
        self.writer_val = ShardWriter(os.path.join(cfg.out_dir, "val"), self.tag, cfg.shard_size, True,
                                      cfg.seed + 1) if cfg.val_fraction > 0 else None
        self.games_f = None
        if cfg.save_games:
            os.makedirs(os.path.join(cfg.out_dir, "games"), exist_ok=True)
            self.games_f = open(os.path.join(cfg.out_dir, "games", f"{self.tag}.jsonl"), "a")
        self.stats_path = os.path.join(cfg.out_dir, "stats", f"{cfg.prefix}.json")
        os.makedirs(os.path.dirname(self.stats_path), exist_ok=True)
        self.s = dict(games_started=0, games=0, positions=0, positions_val=0, plies=0, sims=0, rounds=0,
                      eval_boards=0, searches_full=0, searches_fast=0,
                      white_wins=0, black_wins=0, draws=0, unknown=0, terms={}, resigned=0,
                      noresign_games=0, would_resign=0, false_resign=0, would_draw=0, false_draw=0,
                      draw_adjudicated=0, discarded=0)
        self._last_flush = time.time()
        self._last_stats = 0.0
        self._rate_ref = (time.time(), 0, 0, 0)

    # -- games ---------------------------------------------------------------------------------------
    def _new_game(self) -> Game | None:
        cfg = self.cfg
        gid = self.next_gid
        self.next_gid += 1
        rng = np.random.default_rng([cfg.seed, gid])
        board = chess.Board()
        open_left = 0
        start_fen = None
        pre: list = []
        if self.openings:
            kind, val = self.openings[int(rng.integers(len(self.openings)))]
            if kind == "fen":
                board = chess.Board(val)
                start_fen = board.fen()
            else:
                for u in val:
                    board.push_uci(u)
                pre = list(val)
            if board.outcome(claim_draw=True) is not None:
                return self._new_game()
        elif cfg.open_max_plies > 0:
            open_left = int(rng.integers(cfg.open_min_plies, cfg.open_max_plies + 1))
        resign_enabled = bool(rng.random() >= cfg.no_resign_frac)
        is_val = bool(rng.random() < cfg.val_fraction)
        tree = LockstepTree(cfg.c_puct, cfg.c_puct_base, cfg.fpu_reduction, cfg.virtual_loss)
        g = Game(gid, board, rng, tree, open_left, resign_enabled, is_val)
        g.start_fen = start_fen
        g.moves = pre
        g.n_open = len(pre) or open_left
        self.s["games_started"] += 1
        return g

    def _can_start(self) -> bool:
        c = self.cfg
        if not self.accepting:
            return False
        if c.max_games and self.s["games_started"] >= c.max_games:
            return False
        if c.max_positions and self.s["positions"] + self.s["positions_val"] >= c.max_positions:
            return False
        return True

    def _spawn(self) -> None:
        while len(self.games) < self.cfg.games_in_flight and self._can_start():
            g = self._new_game()
            if g is not None:
                self.games.append(g)
            else:
                break

    @staticmethod
    def _outcome(board: chess.Board):
        """-> (result_white in {1,0,-1}, termination) or None while the game goes on."""
        if board.is_checkmate():
            return (-1 if board.turn == chess.WHITE else 1), "checkmate"
        if not any(board.generate_legal_moves()):
            return 0, "stalemate"
        if board.is_insufficient_material():
            return 0, "insufficient"
        if board.halfmove_clock >= 100:
            return 0, "fifty"
        if board.halfmove_clock >= 4 and board.is_repetition(3):
            return 0, "repetition"
        return None

    def _end_game(self, g: Game, result_white, term: str) -> None:
        s, cfg = self.s, self.cfg
        g.result_white, g.term = result_white, term
        s["games"] += 1
        s["terms"][term] = s["terms"].get(term, 0) + 1
        if result_white is None:
            s["unknown"] += 1
        elif result_white == 1:
            s["white_wins"] += 1
        elif result_white == -1:
            s["black_wins"] += 1
        else:
            s["draws"] += 1
        if term == "resign":
            s["resigned"] += 1
        if term == "adjudicated_draw":
            s["draw_adjudicated"] += 1
        if not g.resign_enabled:
            s["noresign_games"] += 1
            if g.would_resign is not None:
                s["would_resign"] += 1
                if result_white is not None and result_white != (1 if g.would_resign == chess.BLACK else -1):
                    s["false_resign"] += 1  # the side that would have resigned did not lose
            if g.would_draw:
                s["would_draw"] += 1
                if result_white is not None and result_white != 0:
                    s["false_draw"] += 1
        n = len(g.samples)
        if n:
            bb = np.stack([x[0] for x in g.samples])
            meta = np.stack([x[1] for x in g.samples])
            mv = np.array([x[2] for x in g.samples], dtype=np.int16)
            q = np.array([x[3] for x in g.samples], dtype=np.float16)
            white = np.array([x[4] for x in g.samples])
            if result_white is None:
                res = np.full(n, UNKNOWN, dtype=np.int8)
            else:
                res = np.where(white, result_white, -result_white).astype(np.int8)
            (self.writer_val if (g.is_val and self.writer_val is not None) else self.writer).add(bb, meta, mv, res, q)
            s["positions_val" if g.is_val and self.writer_val is not None else "positions"] += n
        s["plies"] += len(g.moves)
        if self.games_f is not None:
            rec = {"id": f"{cfg.seed}-{g.gid}", "start_fen": g.start_fen, "opening": g.n_open, "moves": g.moves,
                   "result": {1: "1-0", -1: "0-1", 0: "1/2-1/2", None: "*"}[result_white], "term": g.term,
                   "resign_enabled": g.resign_enabled, "full_searches": g.n_full, "samples": n,
                   "would_resign": None if g.would_resign is None else ("white" if g.would_resign else "black"),
                   "seconds": round(time.time() - g.t0, 1)}
            self.games_f.write(json.dumps(rec) + "\n")
            self.games_f.flush()
        self.games.remove(g)

    # -- moves ---------------------------------------------------------------------------------------
    def _start_move(self, g: Game) -> None:
        """Root is expanded: add Dirichlet noise (fresh array; cached priors are shared) and set the budget."""
        cfg = self.cfg
        root = g.tree.root
        if cfg.dirichlet_eps > 0 and len(root.moves) > 1:
            noise = g.rng.dirichlet(np.full(len(root.moves), cfg.dirichlet_alpha))
            root.P = ((1.0 - cfg.dirichlet_eps) * root.P + cfg.dirichlet_eps * noise).astype(np.float32)
        g.full = bool(g.rng.random() < cfg.p_full)
        nodes = cfg.full_nodes if g.full else cfg.fast_nodes
        g.target = nodes                      # total root visits (reused-tree visits count)
        g.min_new = max(1, nodes // 4)        # but always search at least this many new nodes
        g.sims_new = 0
        g.started = True

    def _finish_move(self, g: Game) -> None:
        cfg, s = self.cfg, self.s
        root, board, tree = g.tree.root, g.board, g.tree
        best = tree.best_index(root)
        q = tree.root_value(root)
        stm = board.turn
        if g.full:
            bb, meta = encode_board(board)
            g.samples.append((bb, meta, move_to_index(root.moves[best], board), q, stm))
            g.n_full += 1
            s["searches_full"] += 1
        else:
            s["searches_fast"] += 1
        pick = best
        ch = root.children[best]
        mating = ch is not None and ch.term == -1.0
        if not mating and cfg.temperature > 0 and len(g.moves) < cfg.temp_plies:
            w = np.maximum(root.N, 0.0) ** (1.0 / cfg.temperature)
            if w.sum() > 0:
                pick = int(g.rng.choice(len(w), p=w / w.sum()))
        move = root.moves[pick]
        g.moves.append(move.uci())
        board.push(move)
        tree.advance(pick)
        g.started = False
        # --- adjudication bookkeeping (q is from the mover's view)
        ply = len(g.moves)
        g.low[stm] = g.low[stm] + 1 if q <= cfg.resign_q else 0
        g.flat = g.flat + 1 if abs(q) <= cfg.draw_q else 0
        res = self._outcome(board)
        if res is not None:
            self._end_game(g, res[0], res[1])
            return
        if ply >= cfg.resign_min_ply and g.low[stm] >= cfg.resign_moves:
            if g.resign_enabled:
                self._end_game(g, -1 if stm == chess.WHITE else 1, "resign")
                return
            if g.would_resign is None:
                g.would_resign = stm
        if ply >= cfg.draw_ply and g.flat >= cfg.draw_moves:
            if g.resign_enabled:
                self._end_game(g, 0, "adjudicated_draw")
                return
            g.would_draw = True
        if ply >= cfg.max_plies:
            self._end_game(g, None, "max_plies")

    def _open_move(self, g: Game, moves, pri) -> None:
        cfg = self.cfg
        p = pri.astype(np.float64)
        keep = p >= cfg.open_min_prior
        if not keep.any():
            keep = p >= p.max()
        p = np.where(keep, p ** (1.0 / cfg.open_temp), 0.0)
        i = int(g.rng.choice(len(p), p=p / p.sum()))
        g.board.push(moves[i])
        g.moves.append(moves[i].uci())
        g.open_left -= 1
        if g.open_left <= 0:
            g.phase = SEARCH
        res = self._outcome(g.board)
        if res is not None:  # game ended inside the random opening: discard
            self.s["discarded"] += 1
            self.games.remove(g)

    # -- one lockstep round ---------------------------------------------------------------------------------
    def round(self) -> None:
        cfg = self.cfg
        boards: list = []
        segs: list = []  # (game, kind, payload, start, end)
        for g in list(self.games):
            if g.phase == OPEN:
                segs.append((g, "open", None, len(boards), len(boards) + 1))
                boards.append(g.board.copy(stack=False))
                continue
            root = g.tree.root
            if root is None or root.moves is None:
                segs.append((g, "root", None, len(boards), len(boards) + 1))
                boards.append(g.board.copy(stack=False))
                continue
            if not g.started:
                if len(root.moves) == 1:  # forced move: no search, no sample
                    g.target, g.min_new, g.sims_new, g.full, g.started = 0, 0, 0, False, True
                else:
                    self._start_move(g)
            remaining = max(g.target - int(root.nsum + 0.5), g.min_new - g.sims_new)
            if remaining <= 0:
                if len(root.moves) == 1:
                    root.N[0] = 1.0  # best_index needs a visit; nothing is recorded for forced moves
                    root.nsum = 1.0
                self._finish_move(g)
                continue
            k = min(cfg.tree_batch, remaining)
            leaves = g.tree.collect(g.board, k)
            g.sims_new += k
            self.s["sims"] += k
            if leaves:
                segs.append((g, "leaves", leaves, len(boards), len(boards) + len(leaves)))
                boards.extend(l[1] for l in leaves)
        self.s["rounds"] += 1
        if boards:
            self.s["eval_boards"] += len(boards)
            results = self.ev.evaluate(boards)
            for g, kind, payload, a, b in segs:
                if kind == "leaves":
                    g.tree.apply(payload, results[a:b])
                    continue
                moves, pri, v = results[a]
                if not moves:  # no legal moves: cannot happen (game would have ended), drop the game
                    self.s["discarded"] += 1
                    self.games.remove(g)
                elif kind == "open":
                    self._open_move(g, moves, pri)
                else:
                    root = Node()
                    root.expand(moves, pri, v)
                    g.tree.root = root
                    g.started = False
        self._spawn()

    # -- driver --------------------------------------------------------------------------------------------
    def _check_limits(self) -> None:
        c = self.cfg
        now = time.time()
        reason = ""
        if self.stop_requested:
            reason = "signal"
        elif c.deadline and now >= c.deadline:
            reason = "deadline"
        elif c.max_hours and now - self.t_start >= c.max_hours * 3600:
            reason = "max_hours"
        elif c.max_games and self.s["games_started"] >= c.max_games:
            reason = "max_games"
        elif c.max_positions and self.s["positions"] + self.s["positions_val"] >= c.max_positions:
            reason = "max_positions"
        if reason and self.accepting:
            self.accepting = False
            self.stop_reason = reason
            self.t_drain = now
            self.log(f"[selfplay] stopping ({reason}); finishing {len(self.games)} games in flight "
                     f"(max {c.drain_seconds:.0f}s, then salvage)")

    def snapshot(self) -> dict:
        s = self.s
        el = max(time.time() - self.t_start, 1e-9)
        ev = self.ev
        games, pos = s["games"], s["positions"] + s["positions_val"]
        nres = max(s["noresign_games"], 1)
        t0, g0, p0, n0 = self._rate_ref
        dt = max(time.time() - t0, 1e-9)
        snap = dict(s)
        snap.update(
            elapsed_s=round(el, 1), games_per_hour=games / el * 3600, positions_per_hour=pos / el * 3600,
            positions_per_s=pos / el, nodes_per_s=s["sims"] / el,
            recent_nodes_per_s=(s["sims"] - n0) / dt, recent_positions_per_s=(pos - p0) / dt,
            avg_game_plies=s["plies"] / max(games, 1),
            result_dist={"white": s["white_wins"] / max(games, 1), "draw": s["draws"] / max(games, 1),
                         "black": s["black_wins"] / max(games, 1), "unknown": s["unknown"] / max(games, 1)},
            resign_rate=s["resigned"] / max(games, 1),
            false_resign_rate=(s["false_resign"] / s["would_resign"]) if s["would_resign"] else None,
            false_draw_rate=(s["false_draw"] / s["would_draw"]) if s["would_draw"] else None,
            would_resign_rate_in_noresign_games=s["would_resign"] / nres,
            net_calls=ev.net_calls, net_positions=ev.net_positions,
            mean_net_batch=ev.net_positions / max(ev.net_calls, 1),
            mean_round_leaves=s["eval_boards"] / max(s["rounds"], 1),
            cache_hit_rate=ev.hits / max(ev.hits + ev.misses, 1),
            games_in_flight=len(self.games), stop_reason=self.stop_reason, tag=self.tag,
            config=dataclasses.asdict(self.cfg))
        return snap

    def _report(self, force=False) -> None:
        now = time.time()
        if not force and now - self._last_stats < self.cfg.stats_every:
            return
        self._last_stats = now
        snap = self.snapshot()
        tmp = self.stats_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(snap, f, indent=1)
        os.replace(tmp, self.stats_path)
        fr = snap["false_resign_rate"]
        self.log(f"[selfplay] {snap['elapsed_s']:.0f}s games {snap['games']} ({snap['games_per_hour']:.0f}/h) "
                 f"pos {snap['positions'] + snap['positions_val']} ({snap['positions_per_s']:.1f}/s) "
                 f"nodes/s {snap['recent_nodes_per_s']:.0f} len {snap['avg_game_plies']:.0f} "
                 f"W/D/B {snap['result_dist']['white']:.2f}/{snap['result_dist']['draw']:.2f}/"
                 f"{snap['result_dist']['black']:.2f} resign {snap['resign_rate']:.2f} "
                 f"false-resign {'n/a' if fr is None else f'{fr:.2f}'} ({snap['false_resign']}/{snap['would_resign']}) "
                 f"net batch {snap['mean_net_batch']:.0f} cache {snap['cache_hit_rate']:.2f}")
        pos = snap["positions"] + snap["positions_val"]
        self._rate_ref = (now, snap["games"], pos, snap["sims"])

    def run(self) -> dict:
        self.t_drain = 0.0
        self._spawn()
        while self.games:
            self._check_limits()
            if not self.accepting and time.time() - self.t_drain > self.cfg.drain_seconds:
                self.log(f"[selfplay] drain timeout: salvaging {len(self.games)} unfinished games "
                         "(samples keep policy + q, result unknown)")
                for g in list(self.games):
                    self._end_game(g, None, "unfinished")
                break
            self.round()
            self._report()
            if time.time() - self._last_flush > self.cfg.flush_minutes * 60:
                self.flush()
        self.close()
        return self.snapshot()

    def flush(self) -> None:
        self.writer.close()
        if self.writer_val is not None:
            self.writer_val.close()
        self._last_flush = time.time()

    def close(self) -> None:
        self.flush()
        self._report(force=True)
        if self.games_f is not None:
            self.games_f.close()


# ---------------------------------------------------------------------------------------------------------
# CLI / launcher
# ---------------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in dataclasses.fields(SelfPlayConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.type in ("bool", bool):
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        else:
            typ = {"int": int, "float": float, "str": str}[f.type if isinstance(f.type, str) else f.type.__name__]
            ap.add_argument(flag, type=typ, default=f.default)
    return ap


def _child_cmd(cfg: SelfPlayConfig, device: str, idx: int, server: str = "") -> list:
    d = dataclasses.asdict(cfg)
    d.update(device=device, devices="", procs_per_device=0, seed=cfg.seed + idx, prefix=f"{cfg.prefix}{idx:03d}",
             server=server)
    cmd = [sys.executable, "-u", "-m", "chessnet.selfplay"]
    for k, v in d.items():
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            cmd.append(flag if v else "--no-" + k.replace("_", "-"))
        else:
            cmd += [flag, str(v)]
    return cmd


def resolve_devices(spec: str) -> list:
    spec = spec.replace(",", " ").split()
    if not spec or spec == ["auto"]:
        kind = dv.accel_type()
        n = dv.device_count(kind)
        return [f"{kind}:{i}" for i in range(n)] if n > 0 else ["cpu"]
    return spec


def merge_stats(stats: list) -> dict:
    keys = ["games_started", "games", "positions", "positions_val", "plies", "sims", "rounds", "eval_boards",
            "searches_full", "searches_fast", "white_wins", "black_wins", "draws", "unknown", "resigned",
            "noresign_games", "would_resign", "false_resign", "would_draw", "false_draw", "draw_adjudicated",
            "discarded", "net_calls", "net_positions"]
    tot = {k: sum(s.get(k, 0) for s in stats) for k in keys}
    games = max(tot["games"], 1)
    el = max((s.get("elapsed_s", 0) for s in stats), default=1.0) or 1.0
    pos = tot["positions"] + tot["positions_val"]
    tot.update(procs=len(stats), elapsed_s=el, games_per_hour=tot["games"] / el * 3600,
               positions_per_hour=pos / el * 3600, positions_per_s=pos / el, nodes_per_s=tot["sims"] / el,
               avg_game_plies=tot["plies"] / games,
               result_dist={"white": tot["white_wins"] / games, "draw": tot["draws"] / games,
                            "black": tot["black_wins"] / games, "unknown": tot["unknown"] / games},
               resign_rate=tot["resigned"] / games,
               false_resign_rate=(tot["false_resign"] / tot["would_resign"]) if tot["would_resign"] else None,
               false_draw_rate=(tot["false_draw"] / tot["would_draw"]) if tot["would_draw"] else None,
               mean_net_batch=tot["net_positions"] / max(tot["net_calls"], 1))
    return tot


def launch(cfg: SelfPlayConfig, fleet=None) -> int:
    """Start ``procs_per_device`` worker processes on each device, wait, aggregate stats.

    With ``use_server`` (default on accelerators) each device gets one inference server and the workers are CPU-only
    clients of it; pass an already running ``fleet`` (``ServerFleet``, one server per device) to reuse it (serve_bench).
    """
    devices = resolve_devices(cfg.devices or cfg.device)
    os.makedirs(os.path.join(cfg.out_dir, "logs"), exist_ok=True)
    if cfg.max_hours and not cfg.deadline:
        cfg = dataclasses.replace(cfg, deadline=time.time() + cfg.max_hours * 3600, max_hours=0.0)
    procs: list = []
    stopping = []

    def forward(signum, _f):
        stopping.append(signum)
        for p in procs:
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)

    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGUSR1, forward)
    signal.signal(signal.SIGINT, forward)

    own_fleet = False
    if fleet is None and cfg.use_server != "off" and (
            cfg.use_server == "on" or any(dv.is_accel(torch.device(d)) for d in devices)):
        from .inference_server import ServerFleet

        buckets = tuple(int(b) for b in cfg.server_buckets.replace(",", " ").split())
        comp = None if cfg.server_compile == "auto" else cfg.server_compile == "on"
        fleet = ServerFleet([cfg.model], devices, max_batch=cfg.server_batch, buckets=buckets, compile=comp,
                            log_dir=os.path.join(cfg.out_dir, "logs"))
        own_fleet = True
        t0 = time.time()
        print(f"[launch] starting {len(devices)} inference server(s) (compile + warm-up of every batch bucket)",
              flush=True)
        try:
            fleet.start(timeout=3600)
        except Exception as e:
            print(f"[launch] server start-up failed: {e}", flush=True)
            fleet.stop()
            return 1
        print(f"[launch] servers ready after {time.time() - t0:.0f}s", flush=True)
    if stopping:
        if own_fleet:
            fleet.stop()
        return 0
    idx = 0
    for di, d in enumerate(devices):
        for _ in range(cfg.procs_per_device):
            logf = open(os.path.join(cfg.out_dir, "logs", f"{cfg.prefix}{idx:03d}.log"), "a")
            srv = fleet.spec(di) if fleet is not None else ""
            procs.append(subprocess.Popen(_child_cmd(cfg, d, idx, srv), stdout=logf, stderr=subprocess.STDOUT))
            idx += 1
    print(f"[launch] {len(procs)} processes on {devices}, out_dir={cfg.out_dir}"
          f"{', via inference servers' if fleet is not None else ''}", flush=True)

    def aggregate(final=False):
        stats = []
        for i in range(len(procs)):
            try:
                with open(os.path.join(cfg.out_dir, "stats", f"{cfg.prefix}{i:03d}.json")) as f:
                    stats.append(json.load(f))
            except (OSError, ValueError):
                pass
        if not stats:
            return
        m = merge_stats(stats)
        with open(os.path.join(cfg.out_dir, "stats_total.json"), "w") as f:
            json.dump(m, f, indent=1)
        fr = m["false_resign_rate"]
        print(f"[launch] {time.strftime('%T')} procs {m['procs']} games {m['games']} ({m['games_per_hour']:.0f}/h) "
              f"pos {m['positions'] + m['positions_val']} ({m['positions_per_s']:.1f}/s, "
              f"{m['positions_per_hour']:.0f}/h) nodes/s {m['nodes_per_s']:.0f} len {m['avg_game_plies']:.0f} "
              f"W/D/B {m['result_dist']['white']:.2f}/{m['result_dist']['draw']:.2f}/{m['result_dist']['black']:.2f} "
              f"resign {m['resign_rate']:.2f} false-resign {'n/a' if fr is None else f'{fr:.2f}'} "
              f"net batch {m['mean_net_batch']:.0f}", flush=True)

    last = 0.0
    try:
        while any(p.poll() is None for p in procs):
            time.sleep(2)
            if time.time() - last > 120:
                aggregate()
                last = time.time()
    finally:
        for p in procs:                       # never leave workers behind (they would block on a dead server)
            if p.poll() is None:
                p.terminate()
        if own_fleet:
            fleet.stop()
    aggregate(final=True)
    rcs = [p.returncode for p in procs]
    print(f"[launch] all processes exited, return codes {sorted(set(rcs))}", flush=True)
    return 0 if all(r == 0 for r in rcs) else 1


def main(argv=None) -> int:
    cfg = SelfPlayConfig(**vars(build_parser().parse_args(argv)))
    if cfg.procs_per_device > 0:
        return launch(cfg)
    if not cfg.model:
        raise SystemExit("--model is required")
    torch.set_num_threads(max(1, cfg.torch_threads))
    device = dv.resolve_device_name(cfg.device)
    if cfg.server:      # CPU-only worker of an inference server: no accelerator context in this process
        from .inference_server import RemoteEvaluator

        ev = RemoteEvaluator(cfg.server, cache_size=cfg.cache_size, policy_temperature=cfg.policy_temp)
        device = f"server {cfg.server.partition('#')[0]} ({device})"
    else:
        if torch.device(device).type != "cpu":
            dv.set_device(torch.device(device) if torch.device(device).index is not None else torch.device(device, 0))
        ev = Evaluator.from_export(cfg.model, device, cache_size=cfg.cache_size, policy_temperature=cfg.policy_temp)
    sp = SelfPlay(cfg, ev)

    def _stop(signum, _f):
        sp.stop_requested = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGUSR1, _stop)
    signal.signal(signal.SIGINT, _stop)
    sp.log(f"[selfplay] model={cfg.model} device={device} games_in_flight={cfg.games_in_flight} "
           f"nodes full/fast={cfg.full_nodes}/{cfg.fast_nodes} p_full={cfg.p_full} tag={sp.tag}")
    final = sp.run()
    sp.log(f"[selfplay] done: {final['games']} games, {final['positions'] + final['positions_val']} positions, "
           f"{final['positions_per_s']:.1f} pos/s, {final['nodes_per_s']:.0f} nodes/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
