"""Batched PUCT MCTS + network evaluator (DESIGN.md section 8).

Conventions
-----------
* Every edge stores statistics from the point of view of the side that selects it
  (the parent's side to move): ``W[i]`` is the sum of backed-up values, ``Q = W / N``.
  A leaf value ``v`` is from the leaf's side to move, so the last edge on a path
  receives ``-v``, the one above it ``+v`` and so on.
* Virtual loss: while a simulation is in flight, each edge it selected has
  ``N += vl`` and ``W -= vl`` (a loss for the selecting side).  On backup this is
  undone together with adding the real visit: ``N += 1 - vl``, ``W += value + vl``.
* Terminal leaves (no legal moves / insufficient material / 50-move / repetition)
  are detected once when the child node is created and never go to the network.
"""
from __future__ import annotations

import collections
import math
import threading
import time
from dataclasses import dataclass, field

import chess
import chess.polyglot
import numpy as np
import torch

from . import device as dv
from .encoding import POLICY_SIZE, encode_boards, legal_move_indices, unpack_planes

_zobrist = chess.polyglot.zobrist_hash

# Single source of truth for the deployed search configuration: the web server, the UCI engine and the match/rating
# scripts all build their MCTS / Evaluator from these (override per call with make_mcts(ev, c_puct=...)).
# MCTS.__init__ keeps its own library defaults (batch_size=32); everything that plays uses DEFAULT_SEARCH.
# Tuned 2026-12-11 by A/B matches (scripts/mcts_match.py, 2000 games, 400 nodes, vs the old c_puct 2.0 / T 1.0):
# c_puct 1.0 + policy T 1.8 = +187 +- 12 Elo; with tree reuse (web/UCI default) +326 +- 16 at 800 nodes.
# min_rounds 128 (smaller batches = closer to sequential MCTS): +100 +- 10 more on top (400 nodes, tree reuse).
# Re-tuned with min_rounds 128 + reuse (vs c_puct 1.0): c_puct 0.6 -11, 0.7 +10, 0.8 +19, 1.25 -37 (+- 9).
DEFAULT_SEARCH = dict(c_puct=0.8, c_puct_base=19652, fpu_reduction=0.3, virtual_loss=1.0, batch_size=64,
                      min_rounds=128, solver=True)
DEFAULT_EVALUATOR = dict(policy_temperature=1.8)   # Evaluator kwargs used by from_export callers that play
# Optional search features and the value that switches each one off (MCTS keeps these as library defaults; add a key
# to DEFAULT_SEARCH to enable it everywhere that plays).  solver: proven mates/draws are propagated up the tree;
# root_policy_temperature: temperature of the root priors only (None = same as the evaluator's); c_puct_factor:
# multiplies the log growth term of c_puct; draw_score: contempt, the root player values a draw at -draw_score.
STALL_BATCHES = 16   # a fixed-node search stops after this many consecutive batches that reached no new leaf
FEATURE_DEFAULTS = dict(solver=False, root_policy_temperature=None, c_puct_factor=1.0, draw_score=0.0)


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------
class Evaluator:
    """Batched network evaluation with an LRU cache.

    ``model(x[B,19,8,8]) -> (policy_logits[B,4672], value_logits[B,3] as W,D,L)``.
    """

    def __init__(self, model, device="cpu", amp: bool = True, cache_size: int = 200_000,
                 policy_temperature: float = 1.0):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.is_cuda = self.device.type == "cuda"
        self.is_accel = self.device.type in ("cuda", "xpu")
        if self.is_accel:  # match the channels_last inputs so no per-call format conversion happens
            self.model = self.model.to(memory_format=torch.channels_last)
        self.amp = bool(amp) and self.is_accel
        self._init_state(cache_size, policy_temperature)

    def _init_state(self, cache_size, policy_temperature):
        """Cache, temperature and counters (shared with inference_server.RemoteEvaluator)."""
        self.cache_size = int(cache_size)
        self.temperature = float(policy_temperature)
        self.cache: collections.OrderedDict = collections.OrderedDict()
        self.hits = 0
        self.misses = 0
        self.net_calls = 0
        self.net_positions = 0

    @classmethod
    def from_export(cls, path, device="auto", compile: bool = False, **kw):
        from .model import load_exported  # lazy: model.py is written separately

        if device == "auto":
            device = dv.resolve_device_name("auto")
        model, _cfg = load_exported(path, device)
        model.eval()
        if torch.device(device).type in ("cuda", "xpu"):
            model = model.to(memory_format=torch.channels_last)
        if compile and torch.device(device).type in ("cuda", "xpu"):
            model = torch.compile(model, dynamic=True)
        return cls(model, device, **kw)

    def clear_cache(self) -> None:
        self.cache.clear()

    # -- internals ---------------------------------------------------------
    def _forward(self, boards, idx_list, counts):
        """Run the net on ``boards``; return (flat legal logits float32 np, values np)."""
        bb, meta = encode_boards(boards)
        return self._run_net(bb, meta, np.concatenate(idx_list), counts)

    def _run_net(self, bb, meta, idx, counts):
        """The only step that differs between the local and the remote evaluator.  ``bb`` int64[N,12] / ``meta``
        uint8[N,3] are the packed boards, ``idx`` the concatenated per-row legal move indices, ``counts`` the
        number of legal moves per row.  Returns (legal logits float32 [sum(counts)], values float32 [N, 2] with
        columns (W-L, D))."""
        bb_t = torch.from_numpy(bb)
        meta_t = torch.from_numpy(meta)
        rows = np.repeat(np.arange(len(counts), dtype=np.int64) * POLICY_SIZE, counts)
        flat = torch.from_numpy(idx.astype(np.int64, copy=False) + rows)
        if self.is_cuda:
            bb_t = bb_t.pin_memory().to(self.device, non_blocking=True)
            meta_t = meta_t.pin_memory().to(self.device, non_blocking=True)
            flat = flat.pin_memory().to(self.device, non_blocking=True)
        elif self.device.type != "cpu":  # xpu (and any other accelerator): plain copies
            bb_t, meta_t, flat = bb_t.to(self.device), meta_t.to(self.device), flat.to(self.device)
        with torch.inference_mode():
            x = unpack_planes(bb_t, meta_t)
            if self.is_accel:
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.amp):
                pol, val = self.model(x)
            g = pol.float().reshape(-1)[flat]
            p = torch.softmax(val.float(), dim=-1)
            v = p[:, 0] - p[:, 2]
            packed = torch.cat([g, v, p[:, 1]]).cpu().numpy()  # single device->host transfer
        n_logits = int(sum(counts))
        n = len(counts)
        return packed[:n_logits], packed[n_logits:].reshape(2, n).T

    def evaluate(self, boards, draw: bool = False):
        """-> list of (legal moves, priors float32 summing to 1, value in [-1,1] from STM).  With ``draw=True`` every
        entry has a 4th element, the network's draw probability D (1.0 for stalemate, 0.0 for mate)."""
        out = self._evaluate(boards)
        return out if draw else [(r[0], r[1], r[2]) for r in out]

    def _evaluate(self, boards):
        out = [None] * len(boards)
        pending: dict = {}  # key -> list of output positions (dedupes identical positions)
        order = []          # keys in insertion order
        cache = self.cache
        for i, b in enumerate(boards):
            key = (_zobrist(b), min(b.halfmove_clock, 255))
            hit = cache.get(key)
            if hit is not None:
                cache.move_to_end(key)
                out[i] = hit
                self.hits += 1
            else:
                lst = pending.get(key)
                if lst is None:
                    pending[key] = [i]
                    order.append(key)
                else:
                    lst.append(i)
                    self.hits += 1
        if not order:
            return out
        self.misses += len(order)

        todo_boards, idx_list, move_lists, counts, todo_keys = [], [], [], [], []
        for key in order:
            b = boards[pending[key][0]]
            idx, moves = legal_move_indices(b)
            if not moves:  # terminal: no network needed
                v = -1.0 if b.is_check() else 0.0
                res = ([], np.zeros(0, dtype=np.float32), v, 0.0 if v else 1.0)
                for pos in pending[key]:
                    out[pos] = res
                continue
            todo_boards.append(b)
            idx_list.append(idx)
            move_lists.append(moves)
            counts.append(len(moves))
            todo_keys.append(key)
        if todo_boards:
            logits, values = self._forward(todo_boards, idx_list, counts)
            counts_a = np.asarray(counts)
            offsets = np.concatenate([[0], np.cumsum(counts_a)[:-1]])
            logits = logits.astype(np.float64)
            if self.temperature != 1.0:
                logits /= self.temperature
            m = np.maximum.reduceat(logits, offsets)
            e = np.exp(logits - np.repeat(m, counts_a))
            s = np.add.reduceat(e, offsets)
            pri = (e / np.repeat(s, counts_a)).astype(np.float32)
            self.net_calls += 1
            self.net_positions += len(todo_boards)
            for j, key in enumerate(todo_keys):
                o = int(offsets[j])
                res = (move_lists[j], pri[o:o + counts[j]], float(values[j, 0]), float(values[j, 1]))
                for pos in pending[key]:
                    out[pos] = res
                if self.cache_size > 0:
                    cache[key] = res
            while len(cache) > self.cache_size > 0:
                cache.popitem(last=False)
        return out


def make_mcts(evaluator: "Evaluator", **overrides) -> "MCTS":
    """MCTS with the DEFAULT_SEARCH settings, any of which can be overridden."""
    return MCTS(evaluator, **{**DEFAULT_SEARCH, **overrides})


def policy_move(evaluator: Evaluator, board: chess.Board) -> chess.Move:
    """Argmax-prior move (no search)."""
    moves, pri, _ = evaluator.evaluate([board])[0]
    if not moves:
        raise ValueError("no legal moves")
    return moves[int(np.argmax(pri))]


# ---------------------------------------------------------------------------
# Tree
# ---------------------------------------------------------------------------
class Node:
    __slots__ = ("moves", "P", "N", "W", "children", "v0", "nsum", "wsum", "visp", "term", "pend",
                 "proven", "pdist", "est", "P0")

    def __init__(self):
        self.moves = None      # None until evaluated
        self.P = None          # float32 priors
        self.N = None          # float64 visit counts (incl. virtual loss)
        self.W = None          # float64 value sums, selecting side's perspective
        self.children = None
        self.v0 = 0.0          # network value from this node's STM
        self.nsum = 0.0        # sum(N)
        self.wsum = 0.0        # sum(W)
        self.visp = 0.0        # sum of priors of edges with N > 0
        self.term = None       # terminal value from this node's STM, else None
        self.pend = None       # index in the current batch's leaf list
        self.proven = None     # solver: proven result from this node's STM (1 win, 0 draw, -1 loss) else None
        self.pdist = 0         # solver: plies to that result
        self.est = None        # solver: int8 per edge, selector's view: 1 proven win, -1 proven loss, 2 draw, 0 unknown
        self.P0 = None         # root_policy_temperature: the untempered priors once this node has been tempered

    def expand(self, moves, priors, v):
        n = len(moves)
        self.moves = moves
        self.P = priors
        self.N = np.zeros(n)
        self.W = np.zeros(n)
        self.children = [None] * n
        self.v0 = v


def terminal_value(board: chess.Board):
    """Value from the STM's view if the position is terminal, else None."""
    if not any(board.generate_legal_moves()):
        return -1.0 if board.is_check() else 0.0
    if board.is_insufficient_material():
        return 0.0
    hm = board.halfmove_clock
    if hm >= 100:
        return 0.0
    if hm >= 4 and board.is_repetition(2):
        return 0.0
    return None


def terminal_proof(board: chess.Board, term: float):
    """Solver: proven result (from the STM's view) of a terminal ``board`` whose ``terminal_value`` is ``term``.
    Repetition draws depend on the game history, so they are not proven (None)."""
    if term != 0.0:
        return -1
    if board.is_insufficient_material() or board.halfmove_clock >= 100 or not any(board.generate_legal_moves()):
        return 0
    return None


@dataclass
class SearchResult:
    best_move: chess.Move | None
    visits: dict = field(default_factory=dict)
    q: float = 0.0
    nodes: int = 0
    pv: list = field(default_factory=list)
    nps: float = 0.0


class MCTS:
    def __init__(self, evaluator, c_puct=2.0, c_puct_base=19652, fpu_reduction=0.3,
                 batch_size=32, virtual_loss=1.0, min_rounds=32, solver=False, root_policy_temperature=None,
                 c_puct_factor=1.0, draw_score=0.0):
        self.evaluator = evaluator
        self.c_puct = c_puct
        self.c_puct_factor = c_puct_factor
        self.solver = bool(solver)
        self.root_policy_temperature = root_policy_temperature
        self.draw_score = float(draw_score)
        self.c_puct_base = c_puct_base
        self.fpu_reduction = fpu_reduction
        self.batch_size = batch_size
        self.virtual_loss = virtual_loss
        # With a node budget, use at least this many sequential batches: virtual-loss batching flattens the tree,
        # and at small budgets that costs a lot of strength (puzzle Elo of a 20x256 net at 200 nodes: batch 64
        # 2285, 32 2455, 16 2643, 8 2735, 4 2773; at 50 nodes: 64 2070, 16 2256, 4 2529). 0/None disables it.
        self.min_rounds = min_rounds
        self.root: Node | None = None
        self._root_board: chess.Board | None = None  # stackless copy of the root position
        self._tree_turn = None                        # side to move at the root when the tree was started
        self._new_leaves = 0                          # leaves evaluated by the last _run_batch

    def round_batch(self, nodes: int) -> int:
        """Leaves per network call for a search of ``nodes`` nodes: ``batch_size`` capped so the search takes at
        least ``min_rounds`` sequential rounds."""
        if not self.min_rounds:
            return self.batch_size
        return max(1, min(self.batch_size, -(-int(nodes) // int(self.min_rounds))))

    # -- tree reuse ----------------------------------------------------------
    def reset(self):
        self.root = None
        self._root_board = None
        self._tree_turn = None

    def advance(self, move: chess.Move):
        """Re-root on the child reached by ``move`` if it exists and is expanded, else reset."""
        root = self.root
        if root is None or root.moves is None or self._root_board is None:
            self.reset()
            return
        try:
            i = root.moves.index(move)
        except ValueError:
            self.reset()
            return
        child = root.children[i]
        if child is None or child.moves is None:
            self.reset()
            return
        self.root = child
        self._root_board.push(move)

    # -- selection -------------------------------------------------------------
    def _select(self, node: Node) -> int:
        N = node.N
        n = node.nsum
        c = self.c_puct + self.c_puct_factor * math.log((n + self.c_puct_base + 1.0) / self.c_puct_base)
        parent_q = (node.v0 + node.wsum) / (1.0 + n)
        fpu_q = parent_q - self.fpu_reduction * math.sqrt(node.visp)
        q = np.where(N > 0, node.W / np.maximum(N, 1e-9), fpu_q)
        score = q + (c * math.sqrt(n if n > 1.0 else 1.0)) * node.P / (1.0 + N)
        return int(score.argmax())

    def _select_solver(self, node: Node) -> int:
        """_select that always takes a proven-winning edge and avoids proven-losing ones."""
        est = node.est
        if est is not None:
            win = est == 1
            if win.any():
                return int(win.argmax())
        N = node.N
        n = node.nsum
        c = self.c_puct + self.c_puct_factor * math.log((n + self.c_puct_base + 1.0) / self.c_puct_base)
        parent_q = (node.v0 + node.wsum) / (1.0 + n)
        fpu_q = parent_q - self.fpu_reduction * math.sqrt(node.visp)
        q = np.where(N > 0, node.W / np.maximum(N, 1e-9), fpu_q)
        score = q + (c * math.sqrt(n if n > 1.0 else 1.0)) * node.P / (1.0 + N)
        if est is not None:
            lose = est == -1
            if not lose.all():
                score[lose] = -np.inf
        return int(score.argmax())

    def _prove(self, path):
        """The child at the end of ``path`` just became proven: update the edge statuses of its ancestors and prove
        every ancestor that follows (a win edge -> proven win; all edges proven -> loss, or draw if one is a draw)."""
        for j in range(len(path) - 1, -1, -1):
            node, i = path[j]
            p = node.children[i].proven
            est = node.est
            if est is None:
                est = node.est = np.zeros(len(node.moves), dtype=np.int8)
            est[i] = 1 if p == -1 else (-1 if p == 1 else 2)
            if node.proven is not None:
                return
            ch = node.children
            if (est == 1).any():
                node.proven = 1
                node.pdist = 1 + min(ch[k].pdist for k in np.flatnonzero(est == 1))
            elif (est != 0).all():
                if (est == 2).any():
                    node.proven = 0
                    node.pdist = 1 + min(ch[k].pdist for k in np.flatnonzero(est == 2))
                else:
                    node.proven = -1
                    node.pdist = 1 + max(c.pdist for c in ch)
            else:
                return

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

    def _backup_x(self, path, v):
        """_backup for the solver / draw_score paths: below a proven child the proven value replaces ``v``."""
        vl = self.virtual_loss
        dn = 1.0 - vl
        val = -v
        solver = self.solver
        ds = self.draw_score
        j = len(path) - 1
        for node, i in reversed(path):
            if solver:
                p = node.children[i].proven
                if p is not None:
                    val = (-float(p)) if p else (-ds if j % 2 == 0 else ds)
            dw = val + vl
            node.N[i] += dn
            node.W[i] += dw
            node.nsum += dn
            node.wsum += dw
            val = -val
            j -= 1

    def _run_batch_x(self, board: chess.Board, k: int) -> int:
        """_run_batch with the solver and/or draw_score.  Leaf values: W-L + D * (-ds if the leaf's STM is the root
        player else +ds); the leaf's depth parity tells whose turn it is."""
        root = self.root
        vl = self.virtual_loss
        solver, ds = self.solver, self.draw_score
        select = self._select_solver if solver else self._select
        leaves = []
        push, pop = board.push, board.pop
        proven_hit = False
        for _ in range(k):
            node = root
            path = []
            while True:
                i = select(node)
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
                    if solver and child.term is not None:
                        pr = terminal_proof(board, child.term)
                        if pr is not None:
                            child.proven = pr
                            self._prove(path)
                if solver and child.proven is not None:
                    break
                if child.moves is None:
                    break
                node = child
            if solver and child.proven is not None:
                self._backup_x(path, 0.0)
            elif child.term is not None:
                tv = child.term
                if ds and tv == 0.0:
                    tv = -ds if len(path) % 2 == 0 else ds
                self._backup_x(path, tv)
            elif child.pend is None:
                child.pend = len(leaves)
                leaves.append([child, board.copy(stack=False), [path]])
            else:
                leaves[child.pend][2].append(path)
            for _ in path:
                pop()
        if leaves:
            boards = [l[1] for l in leaves]
            if ds:
                results = self.evaluator.evaluate(boards, draw=True)
            else:
                results = [r + (0.0,) for r in self.evaluator.evaluate(boards)]
            for (child, _b, paths), (moves, pri, v, d) in zip(leaves, results):
                if ds:
                    v = v + d * (-ds if len(paths[0]) % 2 == 0 else ds)
                child.expand(moves, pri, v)
                child.pend = None
                for path in paths:
                    self._backup_x(path, v)
        self._new_leaves = len(leaves)
        return k

    def _run_batch(self, board: chess.Board, k: int) -> int:
        if self.solver or self.draw_score:
            return self._run_batch_x(board, k)
        root = self.root
        vl = self.virtual_loss
        leaves = []  # [node, board copy, [paths]]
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
        if leaves:
            results = self.evaluator.evaluate([l[1] for l in leaves])
            for (child, _b, paths), (moves, pri, v) in zip(leaves, results):
                child.expand(moves, pri, v)
                child.pend = None
                for path in paths:
                    self._backup(path, v)
        self._new_leaves = len(leaves)
        return k

    def _apply_root_temp(self, root: Node):
        """Re-temper the root priors to root_policy_temperature (P ~ P_eval ** (T_eval / T_root)); once per node."""
        t = self.root_policy_temperature
        if not t or root.moves is None or root.P0 is not None:
            return
        root.P0 = root.P
        e = float(getattr(self.evaluator, "temperature", 1.0)) / float(t)
        if e == 1.0:
            return
        p = np.power(root.P0.astype(np.float64), e)
        tot = p.sum()
        if not (tot > 0.0 and np.isfinite(tot)):
            return
        root.P = (p / tot).astype(np.float32)
        root.visp = float(root.P[root.N > 0].sum())

    # -- results -----------------------------------------------------------------
    def _best_index(self, root: Node) -> int:
        N = root.N
        q = np.where(N > 0, root.W / np.maximum(N, 1e-9), -2.0)
        # a move that delivers checkmate always wins
        for i, ch in enumerate(root.children):
            if ch is not None and ch.term == -1.0:
                return i
        if self.solver and root.est is not None:
            est = root.est
            win = np.flatnonzero(est == 1)
            if len(win):
                return int(min(win, key=lambda k: root.children[k].pdist))
            lost = est == -1
            if lost.all():   # every move loses: resist longest
                return int(max(range(len(est)), key=lambda k: (root.children[k].pdist, N[k])))
            if lost.any():
                N = np.where(lost, -1.0, N)
                if N.max() <= 0:
                    return int(np.where(lost, -1.0, root.P).argmax())
        top = N.max()
        if top <= 0:
            return int(root.P.argmax())
        cand = np.flatnonzero(N >= top - 1e-9)
        return int(cand[q[cand].argmax()])

    def _pv(self, root: Node, first: int, limit: int = 32):
        pv = [root.moves[first]]
        node = root.children[first]
        while node is not None and node.moves is not None and len(pv) < limit:
            if node.N.max() <= 0:
                break
            j = int(node.N.argmax())
            pv.append(node.moves[j])
            node = node.children[j]
        return pv

    def _result(self, root: Node, done: int, elapsed: float) -> SearchResult:
        best = self._best_index(root)
        visits = {m: int(n) for m, n in zip(root.moves, root.N) if n > 0}
        nb = root.N[best]
        q = float(root.W[best] / nb) if nb > 0 else float(root.v0)
        if self.solver and root.est is not None and root.est[best] in (1, -1):
            q = float(root.est[best])
        return SearchResult(root.moves[best], visits, q, done, self._pv(root, best),
                            done / elapsed if elapsed > 0 else 0.0)

    def search(self, board, nodes=None, movetime=None, stop_event: threading.Event | None = None,
               info_callback=None) -> SearchResult:
        t0 = time.perf_counter()
        key = (_zobrist(board), board.halfmove_clock)
        if self.root is not None and self._root_board is not None:
            rb = self._root_board
            if (_zobrist(rb), rb.halfmove_clock) != key:
                self.reset()
            elif self.draw_score and self._tree_turn != board.turn:
                self.reset()   # values below were signed for the other colour's draw_score
        if self.root is None:
            self.root = Node()
            self._root_board = board.copy(stack=False)
            self._tree_turn = board.turn
        root = self.root
        if root.moves is None:
            if self.draw_score:
                moves, pri, v, d = self.evaluator.evaluate([board], draw=True)[0]
            else:
                moves, pri, v = self.evaluator.evaluate([board])[0]
            if not moves:
                self.reset()
                return SearchResult(None, {}, float(v), 0, [], 0.0)
            if self.draw_score:
                v = v - d * self.draw_score
            root.expand(moves, pri, v)
        if self.root_policy_temperature:
            self._apply_root_temp(root)
        work = board.copy()  # push/pop scratch board carrying the real game history
        done = 0
        last_info = t0
        stall = 0
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            if self.solver and root.proven is not None:
                break   # the root is solved: nothing left to learn, do not burn the budget
            if nodes is not None and done >= nodes:
                break
            now = time.perf_counter()
            if movetime is not None and now - t0 >= movetime:
                break
            k = self.batch_size if nodes is None else min(self.round_batch(nodes), nodes - done)
            done += self._run_batch(work, k)
            if self._new_leaves:
                stall = 0
            else:
                stall += 1
                if stall >= STALL_BATCHES and nodes is not None:
                    break   # every simulation ended on a terminal / proven node: more would only pile on visits
            now = time.perf_counter()
            if info_callback is not None and now - last_info >= 0.5:
                last_info = now
                res = self._result(root, done, now - t0)
                info_callback(done, res.nps, res.q, res.pv)
        return self._result(root, done, time.perf_counter() - t0)
