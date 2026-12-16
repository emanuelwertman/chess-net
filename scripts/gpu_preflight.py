#!/usr/bin/env python
"""Check every visible accelerator (cuda or xpu): alloc + 2048x2048 matmul + sync, one subprocess per card.

    python scripts/gpu_preflight.py [--expect N] [--timeout 120]

Exit 1 if any card fails or hangs, or fewer cards than expected are visible
(--expect defaults to SLURM_GPUS_ON_NODE if set, else 0). Works on CPU-only machines (0 cards).
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

CHILD = r"""
import sys, time, torch
from chessnet import device as dv
kind, idx = sys.argv[1], int(sys.argv[2])
dev = torch.device(kind, idx)
dv.set_device(dev)
t0 = time.time()
a = torch.randn(2048, 2048, device=dev)
b = torch.randn(2048, 2048, device=dev)
c = a @ b
dv.synchronize(dev)
ok = bool(torch.isfinite(c).all().item())
mem = ""
try:
    m = getattr(torch, kind)
    free, total = m.mem_get_info(dev)
    mem = f" free={free/2**30:.1f}G total={total/2**30:.1f}G"
except Exception:
    pass
print(f"{'OK' if ok else 'BAD'} {dv.device_name(dev)} {time.time()-t0:.2f}s{mem}")
sys.exit(0 if ok else 1)
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=float, default=120.0, help="seconds per card")
    env_n = os.environ.get("SLURM_GPUS_ON_NODE", "")
    ap.add_argument("--expect", type=int, default=int(env_n) if env_n.isdigit() else 0)
    a = ap.parse_args(argv)

    from chessnet import device as dv
    kind = dv.accel_type()
    n = dv.device_count(kind) if kind != "cpu" else 0
    print(f"[preflight] host={socket.gethostname()} accel={kind} cards={n} expect={a.expect}", flush=True)
    bad = 0
    if n < a.expect:
        print(f"[preflight] FAIL: only {n} of {a.expect} expected cards visible", flush=True)
        bad += 1
    for i in range(n):
        t0 = time.time()
        try:
            r = subprocess.run([sys.executable, "-c", CHILD, kind, str(i)], capture_output=True, text=True,
                               timeout=a.timeout, cwd=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
            if r.returncode == 0:
                print(f"card {i}: {r.stdout.strip()}", flush=True)
            else:
                bad += 1
                print(f"card {i}: FAIL rc={r.returncode} {(r.stdout + r.stderr).strip()[-300:]}", flush=True)
        except subprocess.TimeoutExpired:
            bad += 1
            print(f"card {i}: FAIL timeout after {time.time() - t0:.0f}s (hung)", flush=True)
    print(f"[preflight] {'FAILED' if bad else 'ok'}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
