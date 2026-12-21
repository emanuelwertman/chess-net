"""ONNX CPU speed-up experiments: static int8 (QDQ / QOperator), fp16 weights; accuracy + speed evaluation.

    python scripts/quantize_onnx.py quant  cpp/nets/xl.onnx cpp/nets/xl_int8.onnx [--format qdq|qop] [--method minmax|percentile|entropy] [--reduce-range] [--exclude first,policy,value]
    python scripts/quantize_onnx.py eval   ref.onnx variant.onnx [--n 2000]
    python scripts/quantize_onnx.py speed  model.onnx [--threads 1] [--batches 1,4,8]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import onnxruntime as ort  # noqa: E402
from export_onnx import sample_positions  # noqa: E402
from chessnet.encoding import board_to_planes, legal_move_indices  # noqa: E402


REAL_FENS = Path("/tmp/claude-1000/s/783421411200/scratchpad/real_fens.json")


def real_fens(n_calib=1500, n_eval=2000, pgn="data/raw/2024-01_head.pgn.zst"):
    """Real-game positions (plies 8-100, one or two per game, games disjoint between calib and eval)."""
    import json, random, subprocess, io
    import chess.pgn
    if REAL_FENS.exists():
        d = json.loads(REAL_FENS.read_text())
        if len(d["calib"]) >= n_calib and len(d["eval"]) >= n_eval:
            return d["calib"][:n_calib], d["eval"][:n_eval]
    rng = random.Random(5)
    proc = subprocess.Popen(["zstd", "-dc", pgn], stdout=subprocess.PIPE, text=True)
    fens = []
    while len(fens) < n_calib + n_eval:
        g = chess.pgn.read_game(proc.stdout)
        if g is None:
            break
        moves = list(g.mainline_moves())
        if len(moves) < 20:
            continue
        hi = min(100, len(moves) - 1)
        plies = sorted(rng.sample(range(8, hi + 1), min(2, hi - 7)))
        b = g.board()
        k = 0
        for i, m in enumerate(moves):
            b.push(m)
            if i + 1 in plies:
                fens.append(b.fen())
    proc.kill()
    # games alternate: put even game indices to calib via interleave by pairs is fiddly -> split by contiguous blocks
    calib, ev = fens[:n_calib], fens[-n_eval:]
    REAL_FENS.write_text(json.dumps({"calib": calib, "eval": ev}))
    return calib, ev


def planes_for(n, seed, which=None):
    if which:
        import chess
        calib, ev = real_fens()
        boards = [chess.Board(f) for f in (calib if which == "calib" else ev)[:n]]
        return boards, np.stack([board_to_planes(b) for b in boards]).astype(np.float32)
    boards = sample_positions(n, seed)
    return boards, np.stack([board_to_planes(b) for b in boards]).astype(np.float32)


class Reader:
    def __init__(self, x, bs=8):
        self.x, self.i, self.bs = x, 0, bs

    def get_next(self):
        if self.i + self.bs > len(self.x):
            return None
        b = self.x[self.i:self.i + self.bs]
        self.i += self.bs
        return {"planes": b}


def quant(a):
    import onnx
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    pre = a.out + ".pre.onnx"
    quant_pre_process(a.inp, pre, skip_symbolic_shape=True)
    m = onnx.load(pre)
    convs = [n for n in m.graph.node if n.op_type in ("Conv", "Gemm", "MatMul")]
    names = [n.name for n in convs]
    ex = [t for t in a.exclude.split(",") if t]
    excl = []
    nblk = 1 + max(int(n.split("blocks.")[1].split("/")[0]) for n in names if "/blocks/blocks." in n)
    for t in ex:
        if t == "first": excl += [n for n in names if n.startswith("/stem")]
        elif t == "policy": excl += ["/policy_conv2/Conv"]
        elif t == "policy1": excl += ["/policy_conv1/Conv"]
        elif t == "valueconv": excl += ["/value_conv/Conv"]
        elif t == "value": excl += ["/value_fc1/Gemm", "/value_fc2/Gemm"]
        elif t == "se": excl += [n for n in names if "/se/" in n]
        elif t.startswith("blkfirst:"):
            k = int(t.split(":")[1]); excl += [n for n in names if "/blocks/blocks." in n and int(n.split("blocks.")[1].split("/")[0]) < k]
        elif t.startswith("blklast:"):
            k = int(t.split(":")[1]); excl += [n for n in names if "/blocks/blocks." in n and int(n.split("blocks.")[1].split("/")[0]) >= nblk - k]
        elif t.startswith("conv2"):   # second conv of every block
            excl += [n for n in names if n.endswith("/conv2/Conv")]
        else: raise SystemExit("unknown exclude " + t)
    print("excluding", len(excl), "of", len(names))
    _, x = planes_for(a.calib, 123, 'calib')
    meth = dict(minmax=CalibrationMethod.MinMax, percentile=CalibrationMethod.Percentile,
                entropy=CalibrationMethod.Entropy)[a.method]
    quantize_static(pre, a.out, Reader(x), quant_format=QuantFormat.QDQ if a.format == "qdq" else QuantFormat.QOperator,
                    op_types_to_quantize=["Conv", "MatMul", "Gemm"], per_channel=True,
                    reduce_range=a.reduce_range, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=meth, nodes_to_exclude=excl,
                    extra_options={"ActivationSymmetric": a.act_sym, "CalibPercentile": a.pct})
    Path(pre).unlink(missing_ok=True)


def fp16(a):
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16
    m = onnx.load(a.inp)
    m = convert_float_to_float16(m, keep_io_types=True)
    onnx.save(m, a.out)


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def evaluate(a):
    boards, x = planes_for(a.n, 777, 'eval')
    idx = [legal_move_indices(b)[0] for b in boards]
    outs = []
    for path in (a.ref, a.var):
        s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        P, V = [], []
        for i in range(0, len(x), 32):
            p, v = s.run(None, {"planes": x[i:i + 32]})
            P.append(p.astype(np.float32)); V.append(v.astype(np.float32))
        outs.append((np.concatenate(P), np.concatenate(V)))
    (p0, v0), (p1, v1) = outs
    q = lambda v: (lambda e: (e[:, 0] - e[:, 2]) / e.sum(1))(np.exp(v - v.max(1, keepdims=True)))
    mae = np.abs(q(v0) - q(v1)).mean()
    kl, agree = [], 0
    for i, ix in enumerate(idx):
        a0, a1 = softmax(p0[i][ix] / 1.8), softmax(p1[i][ix] / 1.8)
        kl.append(float((a0 * (np.log(a0 + 1e-9) - np.log(a1 + 1e-9))).sum()))
        agree += ix[p0[i][ix].argmax()] == ix[p1[i][ix].argmax()]
    print(f"{a.var}: valueMAE={mae:.4f} policyArgmaxAgree={agree / len(idx):.4f} meanKL={np.mean(kl):.5f}")


def speed(a):
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if a.nospin:
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    s = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
    for B in map(int, a.batches.split(",")):
        x = np.random.rand(B, 19, 8, 8).astype(np.float32)
        s.run(None, {"planes": x})
        t = time.time(); n = 0
        while time.time() - t < 3:
            s.run(None, {"planes": x}); n += 1
        dt = (time.time() - t) / n
        print(f"{Path(a.model).name} thr={a.threads} B={B}: {dt * 1e3:.1f} ms/call {B / dt:.1f} pos/s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    q = sp.add_parser("quant"); q.add_argument("inp"); q.add_argument("out")
    q.add_argument("--format", default="qdq"); q.add_argument("--method", default="minmax")
    q.add_argument("--reduce-range", action="store_true"); q.add_argument("--exclude", default="")
    q.add_argument("--calib", type=int, default=1500); q.add_argument("--pct", type=float, default=99.999); q.add_argument("--act-sym", action="store_true")
    f = sp.add_parser("fp16"); f.add_argument("inp"); f.add_argument("out")
    e = sp.add_parser("eval"); e.add_argument("ref"); e.add_argument("var"); e.add_argument("--n", type=int, default=2000)
    s = sp.add_parser("speed"); s.add_argument("model"); s.add_argument("--threads", type=int, default=1)
    s.add_argument("--batches", default="1,4,8"); s.add_argument("--nospin", action="store_true")
    a = ap.parse_args()
    dict(quant=quant, fp16=fp16, eval=evaluate, speed=speed)[a.cmd](a)
