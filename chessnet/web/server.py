"""HTTP backend for playing against a ChessNet model in the browser (see API.md).

``ChessService`` holds all logic (model registry, move/analyze) and is usable without HTTP;
the handler layer is a thin JSON/static-file shim over ``http.server.ThreadingHTTPServer``.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import threading
import time
import traceback
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import chess
import chess.polyglot
import numpy as np
import torch

from .. import device as dv
from ..encoding import q_to_cp
from ..search import DEFAULT_EVALUATOR, DEFAULT_SEARCH, MCTS, Evaluator, make_mcts

VERSION = "0.1.0"
DEFAULT_STATIC = Path(__file__).resolve().parent / "static"
PV_PLIES = 8
TOP_K = 5


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def bad_request(msg):
    return ApiError(400, msg)


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------
class ChessService:
    def __init__(self, models_dir, model: str | None = None, device: str = "auto", max_nodes: int = 3000,
                 batch_size: int = DEFAULT_SEARCH["batch_size"], seed: int | None = None, elo_file=None,
                 tree_reuse: bool = True):
        self.models_dir = Path(models_dir).resolve()
        self.elo_file = Path(elo_file) if elo_file else self.models_dir / "elo.json"
        self._elo_cache = None        # (mtime_ns, size) or None -> parsed dict
        self._elo_key = None
        self._elo_warned = None
        self.device = dv.resolve_device_name(device)
        self.max_nodes = int(max_nodes)
        self.batch_size = int(batch_size)
        self.tree_reuse = bool(tree_reuse)
        self.rng = np.random.default_rng(seed)
        self._meta_cache: dict = {}   # path -> (mtime, size, meta)
        self._extra: dict = {}        # name -> Path for models given outside models_dir
        self._lock = threading.Lock()       # serializes network work
        self._busy_lock = threading.Lock()  # guards the busy counter only
        self._busy = 0
        self.evaluator: Evaluator | None = None
        self.mcts: MCTS | None = None          # the bot's tree (kept between moves when tree_reuse)
        self.hint_mcts: MCTS | None = None     # /api/analyze: throwaway tree, never touches the bot's
        self._tree_pos = None                  # (start board FEN, UCI moves) of the position self.mcts.root is at
        self.model_name: str | None = None
        self.params = 0
        if model:
            self.load_path(Path(model))
        else:
            models = self.list_models()["models"]
            if models:
                self.load(models[0]["name"])

    # -- registry --------------------------------------------------------------
    def _read_meta(self, path: Path) -> dict:
        st = path.stat()
        hit = self._meta_cache.get(path)
        if hit and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
            return hit[2]
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        except Exception:
            ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = ck.get("model_config") if isinstance(ck, dict) else None
        if not isinstance(cfg, dict):
            raise ValueError("not a chessnet export")
        step = ck.get("step")
        meta = {"step": int(step) if step is not None else None,
                "size_mb": round(st.st_size / 1e6, 1),
                "blocks": cfg.get("blocks"), "channels": cfg.get("channels")}
        del ck
        self._meta_cache[path] = (st.st_mtime_ns, st.st_size, meta)
        return meta

    def _name_of(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.models_dir).as_posix()
        except ValueError:
            return path.name

    def _scan(self) -> dict:
        found = {}
        if self.models_dir.is_dir():
            for p in sorted(self.models_dir.rglob("*.pt")):
                if p.is_file():
                    found[p.relative_to(self.models_dir).as_posix()] = p
        for n, p in self._extra.items():
            found.setdefault(n, p)
        return found

    def _load_elo(self) -> dict:
        """Parsed elo.json (cached by mtime); {} when missing/malformed (warns once per file state)."""
        try:
            st = self.elo_file.stat()
            key = (st.st_mtime_ns, st.st_size)
        except OSError:
            self._elo_key, self._elo_cache = None, {}
            return self._elo_cache
        if key == self._elo_key:
            return self._elo_cache
        data: dict = {}
        try:
            raw = json.loads(self.elo_file.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or not isinstance(raw.get("models", {}), dict):
                raise ValueError("expected an object with a 'models' object")
            data = raw
        except Exception as exc:
            print(f"[web] ignoring malformed {self.elo_file}: {exc}", file=sys.stderr)
        self._elo_key, self._elo_cache = key, data
        return data

    @staticmethod
    def _num(v):
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v else None

    def _model_elo(self, entry):
        nodes = entry.get("nodes") if isinstance(entry, dict) else None
        if not isinstance(nodes, dict):
            return None
        out = {}
        for k, v in nodes.items():
            if not isinstance(v, dict):
                continue
            game = self._game_elo(v.get("game"))
            engine = self._engine_elo(v.get("engine"))
            if self._num(v.get("elo")) is None and game is None and engine is None:
                continue
            cens = v.get("censored")
            out[str(k)] = {"elo": self._num(v.get("elo")), "ci95": self._num(v.get("ci95")),
                           "censored": cens if cens in ("above", "below") else None,
                           "puzzles": int(v["puzzles"]) if isinstance(v.get("puzzles"), (int, float)) else None,
                           "game": game, "engine": engine}
        return out or None

    def _engine_elo(self, e):
        """Stockfish-match rating (scripts/sf_to_elo.py 'engine' field) -> {elo, ci95, games, w, d, l, fide,
        fide_range}; None when absent or malformed."""
        if not isinstance(e, dict) or self._num(e.get("elo")) is None:
            return None
        out = {k: self._num(e.get(k)) for k in ("elo", "ci95", "fide", "fide_range")}
        for k in ("games", "w", "d", "l"):
            out[k] = int(e[k]) if isinstance(e.get(k), (int, float)) and not isinstance(e.get(k), bool) else None
        return out

    def _game_elo(self, g):
        """Game-rating estimate (chessnet.gamerating 'game' field) -> {rapid|blitz: {chesscom, lichess, lo, hi,
        extrapolated}, positions}; None when absent or malformed."""
        if not isinstance(g, dict):
            return None
        out = {}
        for tc in ("rapid", "blitz"):
            d = g.get(tc)
            if not isinstance(d, dict) or self._num(d.get("chesscom")) is None:
                continue
            ci = d.get("ci95") if isinstance(d.get("ci95"), (list, tuple)) and len(d.get("ci95")) == 2 else (None, None)
            out[tc] = {"chesscom": self._num(d["chesscom"]), "lichess": self._num(d.get("lichess")),
                       "lo": self._num(ci[0]), "hi": self._num(ci[1]), "extrapolated": bool(d.get("extrapolated"))}
        if not out:
            return None
        out["positions"] = int(g["positions"]) if isinstance(g.get("positions"), (int, float)) else None
        return out

    def list_models(self) -> dict:
        elo = self._load_elo()
        emodels = elo.get("models") if isinstance(elo.get("models"), dict) else {}
        out = []
        for name, p in self._scan().items():
            try:
                out.append({"name": name, **self._read_meta(p), "elo": self._model_elo(emodels.get(name))})
            except Exception as exc:
                print(f"[web] skipping {name}: {exc}", file=sys.stderr)
        out.sort(key=lambda m: (m["step"] is None, -(m["step"] or 0), m["name"]))
        method, note = elo.get("method"), elo.get("note")
        return {"models": out, "current": self.model_name,
                "elo_method": method if isinstance(method, str) else None,
                "elo_note": note if isinstance(note, str) else None}

    def load_path(self, path: Path) -> dict:
        path = Path(path)
        if not path.is_file():
            raise ApiError(404, f"unknown model: {path}")
        name = self._name_of(path)
        if name not in self._scan():
            self._extra[name] = path.resolve()
        return self._load(name, path)

    def load(self, name) -> dict:
        if not isinstance(name, str) or not name:
            raise bad_request("'name' must be a non-empty string")
        path = self._scan().get(name)
        if path is None:
            raise ApiError(404, f"unknown model: {name}")
        return self._load(name, path)

    def _load(self, name: str, path: Path) -> dict:
        with self._work():
            try:
                ev = Evaluator.from_export(str(path), self.device, **DEFAULT_EVALUATOR)
            except Exception as exc:
                raise ApiError(500, f"failed to load {name}: {exc}")
            self.evaluator = ev
            self.mcts = self.hint_mcts = None
            self._tree_pos = None
            self.model_name = name
            self.params = sum(p.numel() for p in ev.model.parameters())
        try:
            step = self._read_meta(path)["step"]
        except Exception:
            step = None
        return {"ok": True, "name": name, "step": step, "params": self.params, "device": self.device}

    # -- status ----------------------------------------------------------------
    def status(self) -> dict:
        return {"model": self.model_name, "device": self.device, "busy": self._busy > 0,
                "max_nodes": self.max_nodes, "version": VERSION}

    class _Work:
        def __init__(self, svc):
            self.svc = svc

        def __enter__(self):
            with self.svc._busy_lock:
                self.svc._busy += 1
            self.svc._lock.acquire()

        def __exit__(self, *a):
            self.svc._lock.release()
            with self.svc._busy_lock:
                self.svc._busy -= 1

    def _work(self):
        return ChessService._Work(self)

    # -- position handling -------------------------------------------------------
    @staticmethod
    def build_board(req: dict) -> chess.Board:
        fen = req.get("start_fen")
        if fen is not None and not isinstance(fen, str):
            raise bad_request("'start_fen' must be a string or null")
        try:
            board = chess.Board(fen) if fen else chess.Board()
        except ValueError as exc:
            raise bad_request(f"invalid start_fen: {exc}")
        moves = req.get("moves", [])
        if not isinstance(moves, list):
            raise bad_request("'moves' must be a list of UCI strings")
        for i, u in enumerate(moves):
            try:
                mv = chess.Move.from_uci(u)
            except (ValueError, TypeError, AttributeError):
                raise bad_request(f"invalid move at index {i}: {u!r}")
            if mv not in board.legal_moves:
                raise bad_request(f"illegal move at index {i}: {u}")
            board.push(mv)
        return board

    @staticmethod
    def _start_key(req) -> str:
        """Normalised FEN of the game's start position (build_board already validated it)."""
        fen = req.get("start_fen")
        return chess.Board(fen).fen() if fen else chess.STARTING_FEN

    @staticmethod
    def game_over_reason(board: chess.Board):
        if board.is_checkmate():
            return "checkmate"
        if board.is_stalemate():
            return "stalemate"
        if board.is_insufficient_material():
            return "insufficient_material"
        if board.is_fifty_moves() or board.can_claim_fifty_moves():
            return "fifty_moves"
        if board.is_repetition(3) or board.can_claim_threefold_repetition():
            return "threefold_repetition"
        return None

    def _nodes(self, req, default):
        n = req.get("nodes", default)
        if isinstance(n, bool) or not isinstance(n, (int, float)):
            raise bad_request("'nodes' must be a number")
        return max(0, min(int(n), self.max_nodes))

    @staticmethod
    def _eval(q: float, turn) -> dict:
        qw = q if turn == chess.WHITE else -q
        return {"q": round(q, 4), "white_score": round((1 + qw) / 2, 4), "cp_white": q_to_cp(qw)}

    @staticmethod
    def _san_line(board: chess.Board, moves) -> list:
        b = board.copy(stack=False)
        out = []
        for m in moves:
            out.append(b.san(m))
            b.push(m)
        return out

    # -- core --------------------------------------------------------------------
    def _think(self, board: chess.Board, nodes: int, temperature: float, pos=None) -> dict:
        """Run the search under the lock; returns the analysis dict for the side to move.
        ``pos`` = (start FEN, UCI moves) identifies the position for tree reuse; None (analyze) uses a throwaway
        tree."""
        if self.evaluator is None:
            raise bad_request("no model loaded")
        t0 = time.perf_counter()
        with self._work():
            ev = self.evaluator
            reused = 0  # visits already in the tree at the root before this search
            if nodes == 0:
                moves, pri, v = ev.evaluate([board])[0]
                order = np.argsort(-pri, kind="stable")
                if temperature > 0:
                    # priors are softmax(logits) at evaluator temperature 1 -> p^(1/T) renormalised
                    w = np.power(np.maximum(pri.astype(np.float64), 1e-12), 1.0 / temperature)
                    pick = int(self.rng.choice(len(moves), p=w / w.sum()))
                else:
                    pick = int(order[0])
                top = [{"move": moves[i].uci(), "visits": 0, "share": float(pri[i]),
                        "prior": float(pri[i]), "q": None} for i in order[:TOP_K]]
                q, pv, total = float(v), [moves[pick]], 0
                best = moves[pick]
                tops_moves = [moves[i] for i in order[:TOP_K]]
            else:
                if pos is not None and self.tree_reuse:
                    mcts = self._bot_tree(ev, pos, board)
                else:
                    if self.hint_mcts is None or self.hint_mcts.evaluator is not ev:
                        self.hint_mcts = make_mcts(ev, batch_size=self.batch_size)
                    mcts = self.hint_mcts
                    mcts.batch_size = self.batch_size
                    mcts.reset()  # stateless
                reused = int(mcts.root.nsum) if mcts.root is not None else 0
                res = mcts.search(board, nodes=nodes)
                if pos is not None and self.tree_reuse:
                    self._tree_pos = pos if mcts.root is not None else None
                root = mcts.root
                best = res.best_move
                q, pv, total = res.q, res.pv, res.nodes
                N, W, P = root.N, root.W, root.P
                idx = [i for i in np.argsort(-N, kind="stable") if N[i] > 0][:TOP_K]
                tot = float(N.sum()) or 1.0
                top = [{"move": root.moves[i].uci(), "visits": int(round(N[i])), "share": float(N[i] / tot),
                        "prior": float(P[i]), "q": float(W[i] / N[i])} for i in idx]
                tops_moves = [root.moves[i] for i in idx]
                if temperature > 0 and not self._is_mate(root, best):
                    vis = [i for i in range(len(N)) if N[i] > 0]
                    w = np.power(N[vis].astype(np.float64), 1.0 / temperature)
                    pick = vis[int(self.rng.choice(len(vis), p=w / w.sum()))]
                    if root.moves[pick] != best:
                        best = root.moves[pick]
                        pv = mcts._pv(root, pick)
                        if len(pv) > PV_PLIES:
                            pv = pv[:PV_PLIES]
                pv = pv[:PV_PLIES]
        for t, m in zip(top, tops_moves):
            t["san"] = board.san(m)
            t["share"], t["prior"] = round(t["share"], 4), round(t["prior"], 4)
            if t["q"] is not None:  # nodes == 0: no per-move value is available (stays null)
                t["q"] = round(t["q"], 4)
        return {"move": best.uci(), "san": board.san(best), "eval": self._eval(q, board.turn),
                "pv": [m.uci() for m in pv], "pv_san": self._san_line(board, pv), "top": top,
                "nodes": int(total), "reused_nodes": reused, "time_ms": int((time.perf_counter() - t0) * 1000), "_best": best}

    def _bot_tree(self, ev, pos, board) -> MCTS:
        """The bot's MCTS, re-rooted onto ``pos`` if that position is reachable from its cached root by the
        moves played since (bot move + replies); otherwise a fresh tree.  History is identical by construction
        (same start FEN and same move prefix), so cached terminal/repetition values stay valid."""
        if self.mcts is None or self.mcts.evaluator is not ev:
            self.mcts = make_mcts(ev, batch_size=self.batch_size)
            self._tree_pos = None
        mcts = self.mcts
        mcts.batch_size = self.batch_size
        old = self._tree_pos
        if old is not None and old[0] == pos[0] and len(pos[1]) > len(old[1]) and pos[1][:len(old[1])] == old[1]:
            for u in pos[1][len(old[1]):]:
                mcts.advance(chess.Move.from_uci(u))  # resets itself when the child is unexpanded
                if mcts.root is None:
                    break
        else:
            mcts.reset()
        rb = mcts._root_board
        if mcts.root is not None and (rb is None or chess.polyglot.zobrist_hash(rb) != chess.polyglot.zobrist_hash(board)
                                      or rb.halfmove_clock != board.halfmove_clock):
            mcts.reset()  # defensive: the re-rooted position is not the requested one
        self._tree_pos = None
        return mcts

    @staticmethod
    def _is_mate(root, best) -> bool:
        i = root.moves.index(best)
        ch = root.children[i]
        return ch is not None and ch.term == -1.0

    def move(self, req: dict) -> dict:
        board = self.build_board(req)
        reason = self.game_over_reason(board)
        if reason:
            raise bad_request(f"game is over: {reason}")
        nodes = self._nodes(req, 400)
        temp = self._temperature(req)
        out = self._think(board, nodes, temp, (self._start_key(req), [m.uci() for m in board.move_stack]))
        best = out.pop("_best")
        board.push(best)
        out["fen_after"] = board.fen()
        out["game_over"] = self.game_over_reason(board)
        return out

    def analyze(self, req: dict) -> dict:
        board = self.build_board(req)
        reason = self.game_over_reason(board)
        if reason:
            if reason == "checkmate":
                q = -1.0 if board.turn == chess.WHITE else 1.0
            else:
                q = 0.0
            return {"game_over": reason,
                    "eval": {"q": q, "white_score": round((1 + q) / 2, 4), "cp_white": q_to_cp(q)}}
        nodes = self._nodes(req, 200)
        out = self._think(board, nodes, 0.0)
        out.pop("_best")
        out["game_over"] = None
        return out

    @staticmethod
    def _temperature(req) -> float:
        t = req.get("temperature", 0.0)
        if t is None:
            return 0.0
        if isinstance(t, bool) or not isinstance(t, (int, float)) or t < 0:
            raise bad_request("'temperature' must be a number >= 0")
        return float(t)


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------
_MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".mjs": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".svg": "image/svg+xml", ".png": "image/png", ".json": "application/json; charset=utf-8",
         ".ico": "image/x-icon"}
_NOCACHE = {".html", ".js", ".mjs", ".css"}
MAX_BODY = 1 << 20


class Handler(BaseHTTPRequestHandler):
    server_version = "ChessNetWeb/" + VERSION
    protocol_version = "HTTP/1.1"

    service: ChessService
    static_dir: Path

    def log_message(self, *a):  # replaced by our own one-line log
        pass

    def _log(self, status, t0):
        sys.stderr.write(f"[web] {self.command} {self.path} {status} {(time.perf_counter() - t0) * 1000:.0f}ms\n")

    def _send(self, status, body: bytes, ctype, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status, obj):
        self._send(status, json.dumps(obj).encode(), "application/json; charset=utf-8",
                   {"Cache-Control": "no-store"})
        return status

    def _dispatch(self, fn):
        t0 = time.perf_counter()
        status = 500
        try:
            status = fn()
        except ApiError as e:
            status = self._json(e.status, {"error": e.message})
        except Exception:
            traceback.print_exc()
            try:
                status = self._json(500, {"error": "internal server error"})
            except Exception:
                pass
        self._log(status, t0)

    def do_GET(self):
        self._dispatch(self._get)

    do_HEAD = do_GET

    def do_POST(self):
        self._dispatch(self._post)

    def _get(self):
        path = urllib.parse.urlsplit(self.path).path
        svc = self.service
        if path == "/api/models":
            return self._json(200, svc.list_models())
        if path == "/api/status":
            return self._json(200, svc.status())
        if path.startswith("/api/"):
            raise ApiError(404, f"unknown endpoint: {path}")
        if path == "/":
            return self._static("index.html")
        if path.startswith("/static/"):
            return self._static(urllib.parse.unquote(path[len("/static/"):]))
        raise ApiError(404, "not found")

    def _post(self):
        path = urllib.parse.urlsplit(self.path).path
        routes = {"/api/load": lambda r: self.service.load(r.get("name")),
                  "/api/move": self.service.move, "/api/analyze": self.service.analyze}
        if path not in routes:
            raise ApiError(404, f"unknown endpoint: {path}")
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise bad_request("bad Content-Length")
        if n > MAX_BODY:
            raise bad_request("request body too large")
        raw = self.rfile.read(n) if n else b""
        try:
            req = json.loads(raw.decode("utf-8") or "{}")
        except (ValueError, UnicodeDecodeError):
            raise bad_request("malformed JSON")
        if not isinstance(req, dict):
            raise bad_request("request body must be a JSON object")
        return self._json(200, routes[path](req))

    def _static(self, rel: str):
        root = self.static_dir.resolve()
        if "\x00" in rel or rel.startswith(("/", "\\")) or ".." in Path(rel.replace("\\", "/")).parts:
            raise ApiError(400, "invalid path")
        target = (root / rel).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            raise ApiError(400, "invalid path")
        if target.is_dir():
            target = target / "index.html"
        if not target.is_file():
            raise ApiError(404, "not found")
        ext = target.suffix.lower()
        ctype = _MIME.get(ext) or mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        hdr = {"Cache-Control": "no-cache"} if ext in _NOCACHE else {}
        self._send(200, target.read_bytes(), ctype, hdr)
        return 200


def make_server(service: ChessService, host: str = "127.0.0.1", port: int = 8000,
                static_dir=None) -> ThreadingHTTPServer:
    h = type("BoundHandler", (Handler,), {"service": service,
                                          "static_dir": Path(static_dir or DEFAULT_STATIC)})
    srv = ThreadingHTTPServer((host, port), h)
    srv.daemon_threads = True
    return srv


def main(argv=None):
    ap = argparse.ArgumentParser(description="Play against a ChessNet model in the browser")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--model", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "xpu"])
    ap.add_argument("--elo-file", default=None, help="Elo estimates JSON (default: <models-dir>/elo.json)")
    ap.add_argument("--max-nodes", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_SEARCH["batch_size"])
    ap.add_argument("--tree-reuse", action=argparse.BooleanOptionalAction, default=True,
                    help="keep the bot's search tree between its moves (default on)")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = auto: min(8, cores) on CPU)")
    ap.add_argument("--static-dir", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.threads > 0:
        torch.set_num_threads(a.threads)
    elif a.device == "cpu" or (a.device == "auto" and dv.accel_type() == "cpu"):
        torch.set_num_threads(min(8, os.cpu_count() or 1))  # >8 threads was slower in benchmarks
    svc = ChessService(a.models_dir, a.model, a.device, a.max_nodes, a.batch_size, elo_file=a.elo_file,
                       tree_reuse=a.tree_reuse)
    if svc.model_name is None:
        print(f"[web] warning: no models found in {a.models_dir}; use the UI/API to load one later",
              file=sys.stderr)
    srv = make_server(svc, a.host, a.port, a.static_dir)
    host, port = srv.server_address[:2]
    print(f"ChessNet web UI: http://{host}:{port}/  (model: {svc.model_name}, device: {svc.device}, "
          f"torch threads: {torch.get_num_threads()})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[web] shutting down")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
