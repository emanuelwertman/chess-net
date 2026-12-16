"""UCI engine (DESIGN.md section 9).

    python -m chessnet.engine --model export.pt [--device auto|cuda|xpu|cpu] [--nodes N] [--policy-only]

``UCIEngine`` takes input/output streams so tests can drive it in-process.
"""
from __future__ import annotations

import argparse
import sys
import threading

import chess

from .encoding import q_to_cp
from .search import DEFAULT_EVALUATOR, DEFAULT_SEARCH, Evaluator, make_mcts, policy_move


class UCIEngine:
    def __init__(self, inp, out, evaluator: Evaluator | None = None, model_path: str | None = None,
                 device: str = "auto", nodes: int = 0, policy_only: bool = False,
                 batch_size: int = DEFAULT_SEARCH["batch_size"], c_puct: float = DEFAULT_SEARCH["c_puct"],
                 move_overhead_ms: int = 100):
        self.inp = inp
        self.out = out
        self._model_path = model_path
        self._device = device
        self.evaluator = evaluator
        self.mcts = None
        self.opt_nodes = int(nodes)
        self.opt_policy_only = bool(policy_only)
        self.opt_batch = int(batch_size)
        self.opt_cpuct = float(c_puct)
        self.opt_overhead = int(move_overhead_ms)
        self.board = chess.Board()
        self._start_fen: str | None = None  # None = standard start
        self._moves: list[chess.Move] = []  # moves applied since the start position
        self._tree_start: str | None = None
        self._tree_moves: list[chess.Move] = []  # position the MCTS root corresponds to
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._release = threading.Event()  # set by stop / ponderhit-completion: bestmove may be sent
        self._timer: threading.Timer | None = None
        self._go_board: chess.Board | None = None
        self._go_params: dict = {}
        self._lock = threading.Lock()

    # -- helpers ---------------------------------------------------------------
    def _send(self, line: str) -> None:
        with self._lock:
            self.out.write(line + "\n")
            try:
                self.out.flush()
            except Exception:
                pass

    def _ensure_model(self) -> None:
        if self.evaluator is None:
            if not self._model_path:
                raise RuntimeError("no model given")
            self.evaluator = Evaluator.from_export(self._model_path, self._device, **DEFAULT_EVALUATOR)
        if self.mcts is None:
            self.mcts = make_mcts(self.evaluator, c_puct=self.opt_cpuct, batch_size=self.opt_batch)

    def _stop_search(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        t = self._thread
        if t is not None and t.is_alive():
            self._stop.set()
            self._release.set()
            t.join()
        self._thread = None

    def _ponderhit(self) -> None:
        """Pondering turns into a normal timed search: stop after the clock budget."""
        t = self._thread
        if t is None or not t.is_alive() or not self._go_params.get("ponder"):
            return
        p = dict(self._go_params)
        p.pop("ponder", None)
        budget = None
        if "movetime" in p:
            budget = p["movetime"] / 1000.0
        else:  # a running ponder search cannot change its node limit: bound it by time instead
            budget = self.time_budget(self._go_board, p)
            if budget is None:
                budget = 1.0
        self._go_params = p
        self._release.set()  # bestmove may be sent as soon as the search ends
        if budget is not None:
            self._timer = threading.Timer(budget, self._stop.set)
            self._timer.daemon = True
            self._timer.start()

    # -- main loop ---------------------------------------------------------------
    def run(self) -> None:
        for line in self.inp:
            if not self.handle(line.strip()):
                break
        self._stop_search()

    def handle(self, line: str) -> bool:
        """Process one command. Returns False on quit."""
        if not line:
            return True
        tok = line.split()
        cmd = tok[0]
        try:
            if cmd == "uci":
                self._send("id name ChessNet")
                self._send("id author chessnet")
                self._send("option name Nodes type spin default %d min 0 max 100000000" % self.opt_nodes)
                self._send("option name BatchSize type spin default %d min 1 max 1024" % self.opt_batch)
                self._send("option name CPuct type string default %g" % self.opt_cpuct)
                self._send("option name PolicyOnly type check default %s" % str(self.opt_policy_only).lower())
                self._send("option name MoveOverhead type spin default %d min 0 max 10000" % self.opt_overhead)
                self._send("uciok")
            elif cmd == "isready":
                try:
                    self._ensure_model()
                except Exception as exc:
                    self._send(f"info string model load failed: {exc}")
                self._send("readyok")
            elif cmd == "ucinewgame":
                self._stop_search()
                if self.mcts is not None:
                    self.mcts.reset()
                if self.evaluator is not None:
                    self.evaluator.clear_cache()
                self._tree_start, self._tree_moves = None, []
            elif cmd == "setoption":
                self._setoption(tok)
            elif cmd == "position":
                self._stop_search()
                self._position(tok[1:])
            elif cmd == "go":
                self._stop_search()
                self._go(tok[1:])
            elif cmd == "stop":
                self._stop_search()
            elif cmd == "ponderhit":
                self._ponderhit()
            elif cmd == "quit":
                self._stop_search()
                return False
        except Exception as exc:  # never die on a bad command
            self._send(f"info string error handling '{cmd}': {exc!r}")
        return True

    def _setoption(self, tok):
        try:
            ni = tok.index("name")
        except ValueError:
            return
        vi = tok.index("value") if "value" in tok else len(tok)
        name = " ".join(tok[ni + 1:vi]).lower()
        value = " ".join(tok[vi + 1:])
        if name == "nodes":
            self.opt_nodes = int(value)
        elif name == "batchsize":
            self.opt_batch = max(1, int(value))
            if self.mcts:
                self.mcts.batch_size = self.opt_batch
        elif name == "cpuct":
            self.opt_cpuct = float(value)
            if self.mcts:
                self.mcts.c_puct = self.opt_cpuct
        elif name == "policyonly":
            self.opt_policy_only = value.lower() in ("true", "1", "on")
        elif name == "moveoverhead":
            self.opt_overhead = int(value)

    def _position(self, tok):
        if not tok:
            return
        if tok[0] == "startpos":
            start_fen, rest = None, tok[1:]
            board = chess.Board()
        elif tok[0] == "fen":
            j = tok.index("moves") if "moves" in tok else len(tok)
            start_fen = " ".join(tok[1:j])
            rest = tok[j:]
            board = chess.Board(start_fen)
            start_fen = board.fen()
        else:
            return
        moves = []
        if rest and rest[0] == "moves":
            for u in rest[1:]:
                mv = chess.Move.from_uci(u)
                if mv not in board.legal_moves:
                    raise ValueError(f"illegal move {u}")
                board.push(mv)
                moves.append(mv)
        # tree reuse: new position extends the position the tree is rooted at
        if (self.mcts is not None and self._tree_start == start_fen
                and moves[:len(self._tree_moves)] == self._tree_moves):
            for mv in moves[len(self._tree_moves):]:
                self.mcts.advance(mv)
            self._tree_moves = list(moves)
        elif self.mcts is not None:
            self.mcts.reset()
            self._tree_start, self._tree_moves = start_fen, list(moves)
        else:
            self._tree_start, self._tree_moves = start_fen, list(moves)
        self.board = board
        self._start_fen = start_fen
        self._moves = moves

    # -- go ------------------------------------------------------------------------
    def _go(self, tok):
        p = {}
        i = 0
        while i < len(tok):
            t = tok[i]
            if t == "infinite" or t == "ponder":
                p[t] = True
            elif t in ("wtime", "btime", "winc", "binc", "movestogo", "movetime", "nodes", "depth", "mate") \
                    and i + 1 < len(tok):
                p[t] = int(tok[i + 1])
                i += 1
            i += 1
        self._ensure_model()
        board = self.board.copy()
        self._stop.clear()
        self._release.clear()
        self._go_board, self._go_params = board, p
        self._thread = threading.Thread(target=self._search_thread, args=(board, p), daemon=True)
        self._thread.start()

    def time_budget(self, board: chess.Board, p: dict) -> float:
        """Seconds to think (DESIGN.md section 9)."""
        white = board.turn == chess.WHITE
        remaining = p.get("wtime" if white else "btime")
        if remaining is None:
            return None
        remaining /= 1000.0
        inc = p.get("winc" if white else "binc", 0) / 1000.0
        mtg = p.get("movestogo") or 30
        budget = remaining / mtg + 0.75 * inc
        budget = min(budget, 0.3 * remaining)
        budget -= self.opt_overhead / 1000.0
        return max(budget, 0.05)

    def _search_thread(self, board: chess.Board, p: dict):
        try:
            self._search(board, p)
        except Exception as exc:
            self._send(f"info string search error: {exc!r}")
            moves = list(board.legal_moves)
            self._send("bestmove " + (moves[0].uci() if moves else "0000"))

    def _search(self, board: chess.Board, p: dict):
        if not any(board.generate_legal_moves()):
            self._send("bestmove 0000")
            return
        hold = bool(p.get("infinite") or p.get("ponder"))
        if self.opt_policy_only:
            mv = policy_move(self.evaluator, board).uci()
            if hold:
                self._release.wait()  # UCI: no bestmove before stop / ponderhit
            self._send("bestmove " + mv)
            return
        # precedence: explicit go nodes/movetime > Nodes option (non-zero) > clock > 1s default
        nodes = p.get("nodes")
        movetime = p["movetime"] / 1000.0 if "movetime" in p else None
        if nodes is None and movetime is None and not hold:
            if self.opt_nodes > 0:
                nodes = self.opt_nodes
            else:
                movetime = self.time_budget(board, p)
                if movetime is None:
                    movetime = 1.0  # bare "go": think for a second
        if hold:
            nodes = movetime = None  # run until stop (or ponderhit budget)
        mcts = self.mcts
        mcts.batch_size = self.opt_batch
        mcts.c_puct = self.opt_cpuct

        def info(n, nps, q, pv):
            self._send(f"info depth {len(pv)} nodes {n} nps {int(nps)} score cp {q_to_cp(q)} "
                       f"pv {' '.join(m.uci() for m in pv)}")

        # remember what position the tree now corresponds to (search resets on mismatch)
        self._tree_start, self._tree_moves = self._start_fen, list(self._moves)
        res = mcts.search(board, nodes=nodes, movetime=movetime, stop_event=self._stop, info_callback=info)
        if hold:
            self._release.wait()  # UCI: do not answer before "stop" / "ponderhit"
        if res.pv:
            info(res.nodes, res.nps, res.q, res.pv)
        self._send("bestmove " + (res.best_move.uci() if res.best_move else "0000"))
        # pre-advance tree on our own move so the next "position ... moves" extends it
        if res.best_move is not None:
            mcts.advance(res.best_move)
            self._tree_moves = list(self._moves) + [res.best_move]


def main(argv=None):
    ap = argparse.ArgumentParser(description="ChessNet UCI engine")
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--nodes", type=int, default=0)
    ap.add_argument("--policy-only", action="store_true")
    ap.add_argument("--batch-size", type=int, default=DEFAULT_SEARCH["batch_size"])
    ap.add_argument("--compile", action="store_true")
    a = ap.parse_args(argv)
    ev = Evaluator.from_export(a.model, a.device, compile=a.compile, **DEFAULT_EVALUATOR)
    UCIEngine(sys.stdin, sys.stdout, evaluator=ev, nodes=a.nodes, policy_only=a.policy_only,
              batch_size=a.batch_size).run()


if __name__ == "__main__":
    main()
