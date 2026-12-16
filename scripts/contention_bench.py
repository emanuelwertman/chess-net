"""Aggregate network calls/s when P processes share one GPU (each: eager bf16 forward loop at a fixed batch).

    python scripts/contention_bench.py --model M --device xpu --procs 1 2 4 8 --batch 64 --secs 20
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def worker(model, device, batch, secs, q, start):
    import torch

    from chessnet.model import load_exported
    torch.set_num_threads(1)
    dev = torch.device(device)
    m, _ = load_exported(model, str(dev))
    m = m.eval().to(dtype=torch.bfloat16, memory_format=torch.channels_last)
    x = torch.randn(batch, 19, 8, 8, device=dev, dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)
    sync = torch.xpu.synchronize if dev.type == "xpu" else (lambda: None)
    with torch.inference_mode():
        for _ in range(5):
            m(x)[0].float().sum().item()
    start.wait()
    n, t0 = 0, time.perf_counter()
    with torch.inference_mode():
        while time.perf_counter() - t0 < secs:
            m(x)[0].float().sum().item()      # host sync every call, as the evaluator does
            n += 1
    sync()
    q.put(n / (time.perf_counter() - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="xpu")
    ap.add_argument("--procs", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--secs", type=float, default=20)
    a = ap.parse_args()
    ctx = mp.get_context("spawn")
    for p in a.procs:
        q, start = ctx.Queue(), ctx.Barrier(p)
        ps = [ctx.Process(target=worker, args=(a.model, a.device, a.batch, a.secs, q, start)) for _ in range(p)]
        for x in ps:
            x.start()
        rates = [q.get() for _ in ps]
        for x in ps:
            x.join()
        tot = sum(rates)
        print(f"procs {p:2d} batch {a.batch}: {tot:7.1f} calls/s total ({tot * a.batch:9,.0f} pos/s), "
              f"{tot / p:6.1f} per proc", flush=True)


if __name__ == "__main__":
    main()
