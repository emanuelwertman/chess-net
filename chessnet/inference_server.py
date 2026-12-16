"""Inference server: ONE process per accelerator card owns the network, many CPU worker processes do tree search.

Why: several processes sharing one card slow each other down badly (aggregate forward calls/s at batch 64 drop from
154 to 56 with 2 processes on a PVC card), while one process cannot feed a fast card (host-side Python per position).
So the workers only touch numpy; the server merges whatever requests are waiting into one padded batch, runs one
(optionally torch.compile'd, bf16, channels_last) forward and hands each worker its slice.

Transport (no pickling of arrays, no fixed sleeps)
* ``Listener`` on a unix socket in a private (0700) directory + authkey.  A client connects, creates a sparse
  scratch file on tmpfs, sends ``{path, cap, maxmv, model}`` and the server memory-maps the same file.
  The client unlinks the file once the server has attached, so nothing is left behind after a crash.
* A request is written into the shared file (packed boards ``bb``/``meta`` from ``encode_boards``, flat per-row legal
  move indices as int16, per-row move counts) and announced with a 9-byte message on the socket; the reply is one
  byte after the server wrote legal-move logits (float32) and values (W-L and the draw probability D) into the file.
* The server ``wait()``s on all client sockets and serves everything that is ready (up to ``max_batch`` positions per
  forward, grouped per model): with a single waiting request there is no added latency, under load requests pile up
  while the GPU is busy and get merged.  Host->device and device->host transfer happen once per merged batch.

Lifetime: the server exits when its parent dies, on SIGTERM, after the last client disconnected (``exit_when_idle``),
or when no client shows up for ``idle_timeout`` seconds.  Clients raise ``ServerGone`` when the socket closes, the
server pid disappears or no reply arrives within ``reply_timeout`` (they never hang).

Typical use (see selfplay.launch, scripts/mcts_match.py, scripts/sf_match.py)::

    fleet = ServerFleet([model_path], ["xpu:0", "xpu:1"]);  fleet.start()
    ev = RemoteEvaluator(fleet.spec(0))          # in a worker process, same interface as search.Evaluator
    ...; fleet.stop()
"""
from __future__ import annotations

import atexit
import multiprocessing as mp
import os
import secrets
import shutil
import signal
import struct
import tempfile
import threading
import time
from multiprocessing.connection import Client, Listener, wait

import numpy as np
import torch

from . import device as dv
from .encoding import POLICY_SIZE, unpack_planes
from .search import Evaluator

DEFAULT_BUCKETS = (64, 128, 256, 512, 1024, 2048)   # on PVC a forward costs the same for batch 1..64
MAX_MOVES = 256                                      # >= 218 legal moves in any chess position
_REQ = struct.Struct("<cii")                         # b'R', n positions, n flat move indices
_PAD = 64                                            # section alignment inside the shared file


class ServerGone(RuntimeError):
    """The inference server died, closed the connection or stopped answering."""


# ---------------------------------------------------------------------------
# shared scratch-file layout (one per client)
# ---------------------------------------------------------------------------
def _layout(cap: int, maxmv: int):
    """(section -> (offset, dtype, shape), total bytes) of a client's shared file."""
    secs = [("bb", np.int64, (cap, 12)), ("meta", np.uint8, (cap, 3)), ("idx", np.int16, (cap * maxmv,)),
            ("counts", np.int32, (cap,)), ("logits", np.float32, (cap * maxmv,)), ("values", np.float32, (cap, 2))]
    out, off = {}, 0
    for name, dt, shape in secs:
        out[name] = (off, dt, shape)
        off += -(-int(np.prod(shape)) * np.dtype(dt).itemsize // _PAD) * _PAD
    return out, off


def _map(path: str, cap: int, maxmv: int, mode: str) -> dict:
    lay, total = _layout(cap, maxmv)
    mm = np.memmap(path, dtype=np.uint8, mode=mode, shape=(total,))
    arrs = {k: np.ndarray(shape, dt, buffer=mm, offset=off) for k, (off, dt, shape) in lay.items()}
    arrs["_mm"] = mm
    return arrs


def _shm_dir() -> str:
    return "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else tempfile.gettempdir()


# ---------------------------------------------------------------------------
# server
# ---------------------------------------------------------------------------
class _Client:
    __slots__ = ("conn", "arrs", "model", "n", "nidx", "cid")

    def __init__(self, conn, arrs, model, cid):
        self.conn, self.arrs, self.model, self.cid = conn, arrs, model, cid
        self.n = self.nidx = 0


class _Model:
    """One network on the server's device: bf16 (or fp32) weights, channels_last, compiled per batch bucket."""

    def __init__(self, path, device, buckets, compile_, dtype, log):
        from .model import load_exported

        self.device = torch.device(device)
        accel = dv.is_accel(self.device)
        model, _ = load_exported(path, "cpu")
        self.dtype = (torch.bfloat16 if accel else torch.float32) if dtype == "auto" else \
            {"bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
        model = model.eval().to(self.device).to(self.dtype)
        if accel:
            model = model.to(memory_format=torch.channels_last)
        self.accel = accel
        self.buckets = tuple(sorted(buckets))
        self.eager = model
        self.net = model
        self.log = log
        self.path = path
        if compile_:
            try:
                import torch._dynamo as dynamo

                dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 4 * len(self.buckets) + 8)
                self.net = torch.compile(model, dynamic=False)
                self.warm()
            except Exception as e:  # compile is an optimisation only: any failure -> eager
                log(f"[server] torch.compile failed ({type(e).__name__}: {str(e)[:300]}); falling back to eager")
                self.net = model
                self.warm()
        else:
            self.warm()

    def warm(self):
        t00 = time.time()
        for b in self.buckets:
            t0 = time.time()
            with torch.inference_mode():
                x = torch.zeros(b, 19, 8, 8, dtype=self.dtype, device=self.device)
                if self.accel:
                    x = x.contiguous(memory_format=torch.channels_last)
                self.net(x)
                self.net(x)
                dv.synchronize(self.device)
            self.log(f"[server] {os.path.basename(os.path.dirname(self.path))}/{os.path.basename(self.path)} "
                     f"bucket {b}: {time.time() - t0:.1f}s")
        self.log(f"[server] warm-up of {len(self.buckets)} buckets took {time.time() - t00:.1f}s")

    def bucket(self, n: int) -> int:
        for b in self.buckets:
            if b >= n:
                return b
        return n  # larger than every bucket (only if max_batch > buckets[-1]): eager shape, compiles once

    def run(self, host: np.ndarray, B: int, n: int, nidx: int) -> np.ndarray:
        """host int64 buffer [bb(B*12) | meta(B) | flat idx(nidx)] -> float32 [nidx logits | n (W-L) | n D]."""
        dev = self.device
        t = torch.from_numpy(host)
        if self.device.type != "cpu":
            t = t.to(dev)                                    # the single host->device copy
        with torch.inference_mode():
            bb = t[:B * 12].view(B, 12)
            m = t[B * 12:B * 13]                              # castling | ep_file << 8 | halfmove << 16 per row
            meta = torch.stack([m & 255, (m >> 8) & 255, m >> 16], dim=1)
            flat = t[B * 13:]
            x = unpack_planes(bb, meta, self.dtype)
            if self.accel:
                x = x.contiguous(memory_format=torch.channels_last)
            pol, val = self.net(x)
            g = pol.float().reshape(-1)[flat]
            p = torch.softmax(val[:n].float(), dim=-1)
            v = p[:, 0] - p[:, 2]
            return torch.cat([g, v, p[:, 1]]).cpu().numpy()           # the single device->host copy


def _serve(spec: dict, ready, log):
    """Server main loop (runs in the server process)."""
    device = spec["device"]
    if torch.device(device).type != "cpu":
        d = torch.device(device)
        dv.set_device(d if d.index is not None else torch.device(device, 0))
    torch.set_num_threads(spec.get("threads", 1))
    t0 = time.time()
    models = [_Model(p, device, spec["buckets"], spec["compile"], spec["dtype"], log) for p in spec["models"]]
    max_batch = int(spec["max_batch"])
    key = bytes.fromhex(spec["key"])
    listener = Listener(spec["address"], family="AF_UNIX", authkey=key)
    os.chmod(spec["address"], 0o600)
    wake_r, wake_w = mp.Pipe(duplex=False)
    clients: dict = {}                    # conn -> _Client
    lock = threading.Lock()
    state = dict(ever=0, stop=False, cid=0)
    st = dict(batches=0, positions=0, requests=0, busy_s=0.0, fwd_s=0.0, by_bucket={})

    def accept_loop():
        while not state["stop"]:
            try:
                conn = listener.accept()
                conn.recv()                                       # hello -> tell the client our limits first
                conn.send(dict(pid=os.getpid(), max_batch=max_batch, n_models=len(models)))
                hello = conn.recv()
                if not 0 <= hello["model"] < len(models) or hello["cap"] > max_batch:
                    conn.send(("error", f"bad model {hello['model']} or cap {hello['cap']}"))
                    conn.close()
                    continue
                arrs = _map(hello["path"], hello["cap"], hello["maxmv"], "r+")
                with lock:
                    state["cid"] += 1
                    clients[conn] = _Client(conn, arrs, hello["model"], state["cid"])
                    state["ever"] += 1
                conn.send(("ok", None))
                wake_w.send_bytes(b"w")
            except (OSError, EOFError):
                if state["stop"]:
                    return
                time.sleep(0.05)
            except Exception as e:  # a bad handshake must not kill the server
                log(f"[server] handshake error: {type(e).__name__}: {e}")

    threading.Thread(target=accept_loop, daemon=True).start()
    ready.set()
    log(f"[server] {device} ready after {time.time() - t0:.1f}s, {len(models)} model(s), max_batch {max_batch}, "
        f"listening on {spec['address']}")
    parent = os.getppid()
    t_last_client = time.time()
    t_stat = time.time()
    rot = 0

    def stats_dict():
        el = max(time.time() - t0, 1e-9)
        return dict(st, elapsed_s=el, mean_batch=st["positions"] / max(st["batches"], 1),
                    clients=len(clients), device=device)

    try:
        while True:
            with lock:
                conns = list(clients)
            if os.getppid() != parent:
                log("[server] parent died; exiting")
                break
            ready_c = wait(conns + [wake_r], timeout=1.0)
            now = time.time()
            if not ready_c:
                if state["ever"] and not conns and spec["exit_when_idle"]:
                    log("[server] all clients gone; exiting")
                    break
                if not conns and now - t_last_client > spec["idle_timeout"]:
                    log("[server] no clients for a long time; exiting")
                    break
            if conns:
                t_last_client = now
            reqs = []
            for c in ready_c:
                if c is wake_r:
                    while wake_r.poll():
                        wake_r.recv_bytes()
                    continue
                cl = clients.get(c)
                if cl is None:
                    continue
                try:
                    msg = c.recv_bytes()
                except (EOFError, OSError):
                    with lock:
                        clients.pop(c, None)
                    c.close()
                    continue
                if msg[:1] == b"R":
                    _, cl.n, cl.nidx = _REQ.unpack(msg)
                    reqs.append(cl)
                elif msg[:1] == b"S":
                    import json

                    c.send_bytes(json.dumps(stats_dict()).encode())
            if reqs:
                rot = (rot + 1) % len(reqs)
                reqs = reqs[rot:] + reqs[:rot]                 # fairness when more is pending than one batch holds
                for mi in sorted({r.model for r in reqs}):
                    group = [r for r in reqs if r.model == mi]
                    while group:
                        batch, tot = [], 0
                        while group and tot + group[0].n <= max_batch:
                            batch.append(group.pop(0))
                            tot += batch[-1].n
                        _forward(models[mi], batch, st)
                        for r in batch:
                            r.conn.send_bytes(b"k")
            if now - t_stat > spec["stats_every"] > 0:
                t_stat = now
                s = stats_dict()
                log(f"[server] {device} {s['requests'] / s['elapsed_s']:.0f} req/s {s['positions'] / s['elapsed_s']:.0f} "
                    f"pos/s mean merged batch {s['mean_batch']:.0f} busy {100 * s['busy_s'] / s['elapsed_s']:.0f}% "
                    f"clients {s['clients']}")
    finally:
        state["stop"] = True
        try:
            listener.close()
            os.unlink(spec["address"])
        except OSError:
            pass
        s = stats_dict()
        log(f"[server] {device} exit: {s['batches']} batches, mean merged batch {s['mean_batch']:.0f}, "
            f"{s['positions']} positions, busy {100 * s['busy_s'] / s['elapsed_s']:.0f}%")


def _forward(model: _Model, batch: list, st: dict):
    """Gather the batch's requests, run one padded forward, scatter logits/values back into the clients' files."""
    t0 = time.perf_counter()
    n = sum(r.n for r in batch)
    nidx = sum(r.nidx for r in batch)
    B = model.bucket(n)
    host = np.zeros(B * 13 + nidx, dtype=np.int64)
    bb = host[:B * 12].reshape(B, 12)
    meta = host[B * 12:B * 13]
    flat = host[B * 13:]
    counts = np.empty(n, dtype=np.int64)
    p = q = 0
    for r in batch:
        a = r.arrs
        bb[p:p + r.n] = a["bb"][:r.n]
        meta[p:p + r.n] = a["meta"][:r.n, 0].astype(np.int64) | (a["meta"][:r.n, 1].astype(np.int64) << 8) \
            | (a["meta"][:r.n, 2].astype(np.int64) << 16)
        flat[q:q + r.nidx] = a["idx"][:r.nidx]
        counts[p:p + r.n] = a["counts"][:r.n]
        p += r.n
        q += r.nidx
    flat += np.repeat(np.arange(n, dtype=np.int64) * POLICY_SIZE, counts)
    t1 = time.perf_counter()
    out = model.run(host, B, n, nidx)
    t2 = time.perf_counter()
    p = q = 0
    for r in batch:
        r.arrs["logits"][:r.nidx] = out[q:q + r.nidx]
        r.arrs["values"][:r.n, 0] = out[nidx + p:nidx + p + r.n]
        r.arrs["values"][:r.n, 1] = out[nidx + n + p:nidx + n + p + r.n]
        p += r.n
        q += r.nidx
    st["batches"] += 1
    st["positions"] += n
    st["requests"] += len(batch)
    st["fwd_s"] += t2 - t1
    st["busy_s"] += time.perf_counter() - t0
    st["by_bucket"][B] = st["by_bucket"].get(B, 0) + 1


def _server_main(spec: dict, ready, log_path: str | None):
    """Entry point of the server process."""
    import sys

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))   # run the finally blocks (socket cleanup)
    signal.signal(signal.SIGINT, signal.SIG_IGN)             # Ctrl-C / USR1 are for the launcher, which stops us
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    out = open(log_path, "a", buffering=1) if log_path else sys.stderr

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=out, flush=True)

    try:
        _serve(spec, ready, log)
    except Exception as e:
        log(f"[server] FATAL {type(e).__name__}: {e}")
        raise


# ---------------------------------------------------------------------------
# launching servers
# ---------------------------------------------------------------------------
class ServerFleet:
    """One server process per device, each hosting every model in ``models`` (clients pick one by index)."""

    def __init__(self, models, devices, max_batch: int = 2048, buckets=None, compile: bool | None = None,
                 dtype: str = "auto", exit_when_idle: bool = True, idle_timeout: float = 3600.0,
                 stats_every: float = 120.0, log_dir: str | None = None, threads: int = 1):
        self.models = [str(m) for m in ([models] if isinstance(models, (str, os.PathLike)) else models)]
        self.devices = list(devices)
        self.opts = dict(max_batch=int(max_batch), buckets=tuple(buckets), dtype=dtype, threads=threads,
                         exit_when_idle=exit_when_idle, idle_timeout=idle_timeout, stats_every=stats_every)
        self.compile = compile
        self.log_dir = log_dir
        self.dir = tempfile.mkdtemp(prefix="chessnet_srv_", dir=_shm_dir())   # mkdtemp: mode 0700
        self.key = secrets.token_hex(16)
        self.procs: list = []
        self.events: list = []
        atexit.register(self.stop)

    def _spec(self, i: int) -> dict:
        d = self.devices[i]
        comp = self.compile if self.compile is not None else dv.is_accel(torch.device(d))
        mb = self.opts["max_batch"]
        # accelerator: few big buckets (a forward costs the same up to 64); cpu: padding costs, so fine buckets
        bk = self.opts["buckets"] or (DEFAULT_BUCKETS if dv.is_accel(torch.device(d)) else tuple(2 ** k for k in range(12)))
        buckets = tuple(b for b in bk if b <= mb) or (mb,)
        return {**self.opts, "buckets": buckets, "device": d, "compile": comp, "models": self.models, "key": self.key,
                "address": os.path.join(self.dir, f"s{i}.sock")}

    def spec(self, i: int) -> str:
        """Connection string for server i (what RemoteEvaluator takes): 'socket-path#authkey'."""
        return f"{os.path.join(self.dir, f's{i}.sock')}#{self.key}"

    def start(self, wait_ready: bool = True, timeout: float = 3600.0):
        ctx = mp.get_context("spawn")
        for i in range(len(self.devices)):
            ev = ctx.Event()
            lp = os.path.join(self.log_dir, f"server{i}.log") if self.log_dir else None
            if lp:
                os.makedirs(self.log_dir, exist_ok=True)
            p = ctx.Process(target=_server_main, args=(self._spec(i), ev, lp), daemon=True)
            p.start()
            self.procs.append(p)
            self.events.append(ev)
        if wait_ready:
            self.wait_ready(timeout)
        return self

    def wait_ready(self, timeout: float = 3600.0, abort=lambda: False):
        t0 = time.time()
        for i, ev in enumerate(self.events):
            while not ev.wait(0.5):
                if not self.procs[i].is_alive():
                    raise ServerGone(f"server {i} ({self.devices[i]}) died during start-up "
                                     f"(exit code {self.procs[i].exitcode})")
                if abort() or time.time() - t0 > timeout:
                    raise ServerGone(f"server {i} not ready after {time.time() - t0:.0f}s")

    def alive(self, i: int) -> bool:
        return self.procs[i].is_alive()

    def stats(self, i: int) -> dict:
        with RemoteEvaluator(self.spec(i), cache_size=0, cap=1) as c:
            return c.server_stats()

    def stop(self, grace: float = 20.0):
        t_end = time.time() + grace
        for p in self.procs:
            if p.is_alive():
                p.join(max(0.0, t_end - time.time())) if self.opts["exit_when_idle"] else None
            if p.is_alive():
                p.terminate()
        for p in self.procs:
            p.join(10)
            if p.is_alive():
                p.kill()
        self.procs = []
        shutil.rmtree(self.dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# client
# ---------------------------------------------------------------------------
class RemoteEvaluator(Evaluator):
    """Drop-in ``Evaluator`` whose network runs in an inference server (same cache, temperature, counters)."""

    def __init__(self, spec: str, model: int = 0, cache_size: int = 200_000, policy_temperature: float = 1.0,
                 cap: int = 1024, connect_timeout: float = 1800.0, reply_timeout: float = 600.0):
        self._init_state(cache_size, policy_temperature)
        self.device = torch.device("cpu")   # nothing runs here
        self.spec, self.model_index, self.cap, self.maxmv = spec, int(model), int(cap), MAX_MOVES
        self.reply_timeout = reply_timeout
        address, _, key = spec.partition("#")
        t0 = time.time()
        while True:                          # the server may still be compiling: wait for its socket
            try:
                self.conn = Client(address, family="AF_UNIX", authkey=bytes.fromhex(key))
                break
            except (FileNotFoundError, ConnectionRefusedError, ConnectionResetError, EOFError):
                if time.time() - t0 > connect_timeout:
                    raise ServerGone(f"cannot connect to inference server {address}")
                time.sleep(0.2)
        self.conn.send("hello")
        info = self._recv_obj(30.0)
        self.server_pid = info["pid"]
        self.cap = max(1, min(self.cap, info["max_batch"]))
        fd, path = tempfile.mkstemp(prefix="chessnet_cl_", dir=_shm_dir())
        try:
            os.ftruncate(fd, _layout(self.cap, self.maxmv)[1])
            os.close(fd)
            self.arrs = _map(path, self.cap, self.maxmv, "r+")
            self.conn.send(dict(path=path, cap=self.cap, maxmv=self.maxmv, model=self.model_index))
            ok, err = self._recv_obj(30.0)
            if ok != "ok":
                raise ServerGone(f"server refused the connection: {err}")
        finally:
            try:
                os.unlink(path)              # both sides hold mappings now
            except OSError:
                pass

    def _recv_obj(self, timeout):
        if not self.conn.poll(timeout):
            raise ServerGone("no handshake answer from the inference server")
        return self.conn.recv()

    def close(self):
        try:
            self.conn.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def _wait_reply(self) -> bytes:
        t0 = time.time()
        while True:
            try:
                if self.conn.poll(2.0):
                    return self.conn.recv_bytes()
            except (EOFError, OSError) as e:
                raise ServerGone("inference server closed the connection") from e
            try:
                os.kill(self.server_pid, 0)
            except OSError:
                raise ServerGone("inference server process is gone") from None
            if time.time() - t0 > self.reply_timeout:
                raise ServerGone(f"no reply from the inference server within {self.reply_timeout:.0f}s")

    def server_stats(self) -> dict:
        import json

        self.conn.send_bytes(b"S")
        return json.loads(self._wait_reply())

    def _run_net(self, bb, meta, idx, counts):
        """Same contract as Evaluator._run_net, executed by the server (chunked if a request exceeds the slot)."""
        n = len(counts)
        counts = np.asarray(counts, dtype=np.int32)
        offs = np.concatenate([[0], np.cumsum(counts, dtype=np.int64)])
        logits, values = [], []
        a = 0
        while a < n:
            b = min(n, a + self.cap)
            while offs[b] - offs[a] > self.cap * self.maxmv:   # essentially never: >256 moves per row on average
                b -= 1
            if b == a:
                raise ValueError("a position with more legal moves than the slot allows")
            k, m = b - a, int(offs[b] - offs[a])
            ar = self.arrs
            ar["bb"][:k] = bb[a:b]
            ar["meta"][:k] = meta[a:b]
            ar["idx"][:m] = idx[offs[a]:offs[b]]
            ar["counts"][:k] = counts[a:b]
            try:
                self.conn.send_bytes(_REQ.pack(b"R", k, m))
            except (OSError, ValueError) as e:
                raise ServerGone("inference server closed the connection") from e
            self._wait_reply()
            logits.append(ar["logits"][:m].copy())
            values.append(ar["values"][:k].copy())
            a = b
        return (logits[0], values[0]) if len(logits) == 1 else (np.concatenate(logits), np.concatenate(values))


def serve_forever(models, device, address: str, key: str, **kw):
    """Run one server in the current process (debug helper): ``python -m chessnet.inference_server``."""
    ev = mp.get_context("spawn").Event()
    spec = dict(max_batch=2048, buckets=DEFAULT_BUCKETS, dtype="auto", threads=1, exit_when_idle=False,
                idle_timeout=1e9, stats_every=30.0, compile=dv.is_accel(torch.device(device)), models=list(models),
                key=key, address=address, device=device)
    spec.update(kw)
    _server_main(spec, ev, None)


# ---------------------------------------------------------------------------
# helpers for the match scripts (mcts_match, sf_match)
# ---------------------------------------------------------------------------
def add_server_args(ap) -> None:
    ap.add_argument("--server", choices=["auto", "on", "off"], default="auto",
                    help="inference server per card, workers are CPU-only clients (auto: on for xpu/cuda); "
                         "off: every worker owns its Evaluator on the device")
    ap.add_argument("--server-batch", type=int, default=2048, help="max positions merged into one forward")
    ap.add_argument("--server-buckets", default="", help="padded batch sizes, comma separated (default 64..2048)")
    ap.add_argument("--server-compile", choices=["auto", "on", "off"], default="auto")


def card_devices(device: str) -> list:
    """'cpu' -> ['cpu']; 'xpu'/'cuda'/'auto' -> every visible card of that kind; 'xpu:1' -> ['xpu:1']."""
    device = dv.resolve_device_name(device)
    if ":" in device or device == "cpu":
        return [device]
    n = dv.device_count(device)
    return [f"{device}:{i}" for i in range(n)] if n > 0 else [device]


def make_fleet(args, models, log=print):
    """Start the ServerFleet for ``args.device`` (None when --server resolves to off). Caller must stop() it."""
    devices = card_devices(args.device)
    if args.server == "off" or (args.server == "auto" and not dv.is_accel(torch.device(devices[0]))):
        return None
    buckets = tuple(int(b) for b in args.server_buckets.replace(",", " ").split())
    comp = None if args.server_compile == "auto" else args.server_compile == "on"
    fleet = ServerFleet(models, devices, max_batch=args.server_batch, buckets=buckets, compile=comp,
                        exit_when_idle=False)
    t0 = time.time()
    log(f"starting {len(devices)} inference server(s) on {devices} (compile + warm-up of every batch bucket)")
    try:
        fleet.start(timeout=3600)
    except BaseException:
        fleet.stop()
        raise
    log(f"inference servers ready after {time.time() - t0:.0f}s")
    return fleet


def claim_server(specs: list, counter) -> str:
    """Round-robin server assignment for pool workers: ``counter`` is a shared multiprocessing.Value('i')."""
    with counter.get_lock():
        i = counter.value
        counter.value += 1
    return specs[i % len(specs)]
