"""Network inference latency/throughput per call on one device, for several ways of running the model.

    python scripts/infer_bench.py --model models/large_pvc/export.pt --device xpu --batches 1 16 64 256 1024

Variants: eager+autocast (what Evaluator does today), eager with bf16 weights (no autocast), and torch.compile
with bf16 weights at fixed shapes. Also times Evaluator.evaluate end to end on real positions.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chess  # noqa: E402
import torch  # noqa: E402

from chessnet.encoding import encode_boards, unpack_planes  # noqa: E402
from chessnet.model import load_exported  # noqa: E402
from chessnet.search import Evaluator  # noqa: E402


def sync(dev):
    if dev.type == "xpu":
        torch.xpu.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def boards_n(n):
    out, b = [], chess.Board()
    import random
    rng = random.Random(0)
    while len(out) < n:
        if b.is_game_over() or b.ply() > 60:
            b = chess.Board()
        b.push(rng.choice(list(b.legal_moves)))
        out.append(b.copy())
    return out


def bench(fn, x, dev, reps):
    for _ in range(3):
        fn(x)
    sync(dev)
    t = time.perf_counter()
    for _ in range(reps):
        fn(x)
    sync(dev)
    return (time.perf_counter() - t) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 16, 64, 256, 1024])
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    dev = torch.device(a.device)
    base, _ = load_exported(a.model, str(dev))
    base = base.eval().to(memory_format=torch.channels_last)

    def inputs(n):
        bb, meta = encode_boards(boards_n(n))
        x = unpack_planes(torch.from_numpy(bb).to(dev), torch.from_numpy(meta).to(dev))
        return x.contiguous(memory_format=torch.channels_last)

    def eager_amp(x):
        with torch.inference_mode(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
            return base(x)

    m16, _ = load_exported(a.model, str(dev))
    m16 = m16.eval().to(dtype=torch.bfloat16, memory_format=torch.channels_last)

    def eager_bf16(x):
        with torch.inference_mode():
            return m16(x.to(torch.bfloat16))

    mc = torch.compile(m16, dynamic=False)

    def compiled(x):
        with torch.inference_mode():
            return mc(x.to(torch.bfloat16))

    print(f"device {dev} torch {torch.__version__}", flush=True)
    for name, fn in (("eager+autocast", eager_amp), ("eager bf16", eager_bf16), ("compiled bf16", compiled)):
        for n in a.batches:
            x = inputs(n)
            t0 = time.perf_counter()
            if name.startswith("compiled"):
                fn(x); sync(dev)                                   # compile for this shape
            tc = time.perf_counter() - t0
            dt = bench(fn, x, dev, a.reps)
            print(f"{name:15s} batch {n:5d}: {dt * 1e3:8.2f} ms/call {n / dt:10,.0f} pos/s"
                  + (f"  (compile {tc:.0f}s)" if name.startswith("compiled") else ""), flush=True)

    ev = Evaluator.from_export(a.model, str(dev), cache_size=0)
    for n in a.batches:
        bs = boards_n(n)
        ev.evaluate(bs)
        sync(dev)
        t = time.perf_counter()
        for _ in range(a.reps):
            ev.evaluate(bs)
        dt = (time.perf_counter() - t) / a.reps
        print(f"Evaluator.evaluate batch {n:5d}: {dt * 1e3:8.2f} ms/call {n / dt:10,.0f} pos/s", flush=True)
    # host-side cost alone
    bs = boards_n(1024)
    t = time.perf_counter()
    for _ in range(5):
        encode_boards(bs)
    print(f"encode_boards: {(time.perf_counter() - t) / 5 / 1024 * 1e6:.1f} us/board", flush=True)


if __name__ == "__main__":
    main()
