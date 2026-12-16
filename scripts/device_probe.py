#!/usr/bin/env python
"""Synthetic training-throughput probe (no dataset needed), single process or torchrun/DDP.

    python scripts/device_probe.py --config configs/large.yaml --batch-sizes 512,1024,2048,4096
    torchrun --standalone --nproc_per_node=8 scripts/device_probe.py --config configs/large.yaml \
        --batch-sizes 1024,2048 --bucket-mb 100 --out probe.jsonl

Runs the REAL training step (chessnet.train.train_step: loss, autocast, channels_last, compile, DDP,
optimizer, grad clip, EMA) on random but valid on-device batches. Batch sizes are PER RANK; the printed
pos/s is global. Only rank 0 prints / writes.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from chessnet import device as dv  # noqa: E402
from chessnet.config import load_config  # noqa: E402
from chessnet.model import build_model  # noqa: E402
from chessnet.train import (EMA, compile_mode_for, make_amp_ctx, make_optimizer,  # noqa: E402
                            train_step, wrap_ddp)


def synthetic_batch(bs: int, device, gen: torch.Generator) -> dict:
    """Random packed rows with the dtypes/shapes the trainer sees after PackedDataset widening."""
    g = dict(generator=gen, device=device)
    return {
        "bb": torch.randint(-2**63, 2**63 - 1, (bs, 12), dtype=torch.int64, **g),
        "meta": torch.cat([torch.randint(0, 16, (bs, 1), dtype=torch.uint8, **g),   # castling bits
                           torch.randint(0, 9, (bs, 1), dtype=torch.uint8, **g),    # ep file (8 = none)
                           torch.randint(0, 100, (bs, 1), dtype=torch.uint8, **g)], 1),  # halfmove clock
        "move": torch.randint(0, 4672, (bs,), dtype=torch.int64, **g),
        "result": torch.randint(-1, 2, (bs,), dtype=torch.int8, **g),
        "q": (torch.rand(bs, **g) * 2 - 1).float(),
    }


def probe_one(cfg, bs, warmup, steps, device, kind, rank, world, local_rank, compile_on, cmode, bucket_mb):
    mc, tc = cfg["model"], cfg["train"]
    torch.manual_seed(cfg["run"]["seed"])
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[tc["amp_dtype"]]
    amp_ctx = make_amp_ctx(kind, amp_dtype)
    scaler = torch.amp.GradScaler("cuda") if (kind == "cuda" and amp_dtype == torch.float16) else None
    channels_last = bool(tc["channels_last"]) and kind != "cpu"
    raw = build_model(mc).to(device)
    if channels_last:
        raw = raw.to(memory_format=torch.channels_last)
    ema = EMA(raw, tc["ema_decay"]) if tc["ema_decay"] and tc["ema_decay"] > 0 else None
    opt = make_optimizer(raw, tc, kind)
    fmodel = wrap_ddp(raw, tc, kind, local_rank, bucket_mb) if world > 1 else raw
    if compile_on and kind != "cpu":
        fmodel = torch.compile(fmodel, mode=cmode, dynamic=False)
    fmodel.train()
    gen = torch.Generator(device=device)
    gen.manual_seed(1234 + rank)
    batches = [synthetic_batch(bs, device, gen) for _ in range(4)]
    acc = torch.zeros((), device=device)
    dv.reset_peak_memory_stats(device)

    def step(i):
        nonlocal acc
        lr = tc["lr"] * min(1.0, (i + 1) / max(warmup, 1))
        for gr in opt.param_groups:
            gr["lr"] = lr
        loss, *_ = train_step(fmodel, raw, opt, scaler, batches[i % 4], tc, amp_ctx, channels_last, device)
        if ema is not None and (i + 1) % int(tc["ema_every"]) == 0:
            ema.update(int(tc["ema_every"]))
        acc = acc + loss.detach()

    t_c = time.time()
    for i in range(warmup):
        step(i)
    dv.synchronize(device)
    warm_s = time.time() - t_c
    if world > 1:
        dist.barrier()
    t0 = time.time()
    for i in range(steps):
        step(warmup + i)
    dv.synchronize(device)
    dt = time.time() - t0
    if world > 1:  # slowest rank defines the step time
        t = torch.tensor([dt], device=device, dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        dt = t.item()
    loss_v = float(acc.item()) / (warmup + steps)
    return {"batch_per_rank": bs, "world": world, "global_batch": bs * world,
            "pos_per_s": bs * world * steps / dt, "step_ms": 1000 * dt / steps,
            "peak_mem_gb": dv.max_memory_allocated(device) / 2**30, "warmup_s": warm_s,
            "mean_loss": loss_v, "accel": kind, "compile": bool(compile_on and kind != "cpu"),
            "bucket_mb": float(bucket_mb), "steps": steps}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="+", action="extend", default=[], dest="overrides", metavar="k=v")
    ap.add_argument("--batch-sizes", default="512,1024,2048,4096", help="per-rank batch sizes")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--compile-mode", default=None, help="default: train.compile_mode[_xpu]")
    ap.add_argument("--bucket-mb", type=float, default=None, help="DDP bucket_cap_mb (default train.ddp_bucket_mb)")
    ap.add_argument("--out", default=None, help="append JSON lines here (rank 0)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.overrides)
    tc = cfg["train"]

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    kind = dv.accel_type()
    if kind != "cpu":
        device = torch.device(kind, local_rank if world > 1 else 0)
        dv.set_device(device)
    else:
        device = torch.device("cpu")
    if world > 1:
        dist.init_process_group(dv.dist_backend(kind), timeout=datetime.timedelta(minutes=30))
    if kind == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    cmode = a.compile_mode or compile_mode_for(tc, kind)
    bucket = a.bucket_mb if a.bucket_mb is not None else tc["ddp_bucket_mb"]
    if rank == 0:
        print(f"[probe] host={os.uname().nodename} accel={kind} device={dv.device_name(device)} world={world} "
              f"torch={torch.__version__} compile={not a.no_compile and kind != 'cpu'} mode={cmode} "
              f"bucket_mb={bucket} amp={tc['amp_dtype']}", flush=True)
    out = open(a.out, "a") if (a.out and rank == 0) else None
    try:
        for bs in [int(x) for x in a.batch_sizes.split(",") if x.strip()]:
            try:
                r = probe_one(cfg, bs, a.warmup, a.steps, device, kind, rank, world, local_rank,
                              not a.no_compile, cmode, bucket)
            except RuntimeError as e:  # torch.OutOfMemoryError is a RuntimeError
                if "out of memory" not in str(e).lower():
                    raise
                r = {"batch_per_rank": bs, "world": world, "error": "oom"}
            if rank == 0:
                if "error" in r:
                    print(f"batch/rank {bs:>5}  OOM", flush=True)
                else:
                    print(f"batch/rank {bs:>5}  global {r['global_batch']:>6}  {r['pos_per_s']:>10,.0f} pos/s  "
                          f"step {r['step_ms']:8.1f} ms  peak {r['peak_mem_gb']:6.2f} GB  "
                          f"(warmup {r['warmup_s']:.0f}s)", flush=True)
                if out:
                    out.write(json.dumps(r) + "\n")
                    out.flush()
            if "error" in r:
                break
    finally:
        if out:
            out.close()
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
