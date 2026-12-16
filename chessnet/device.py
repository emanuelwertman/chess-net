"""Accelerator handling in one place: CUDA (NVIDIA), XPU (Intel, torch.xpu) or CPU.

``accel_type()`` honours ``CHESSNET_DEVICE=cuda|xpu|cpu``; otherwise cuda > xpu > cpu. The helpers
below only use the public ``torch.cuda`` / ``torch.xpu`` APIs (no intel_extension_for_pytorch).
"""
from __future__ import annotations

import os

import torch


def _xpu_available() -> bool:
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def accel_type() -> str:
    forced = os.environ.get("CHESSNET_DEVICE", "").strip().lower()
    if forced in ("cuda", "xpu", "cpu"):
        return forced
    if torch.cuda.is_available():
        return "cuda"
    return "xpu" if _xpu_available() else "cpu"


def _mod(kind):
    """torch.cuda / torch.xpu for a device-type string or torch.device; None for cpu."""
    kind = getattr(kind, "type", kind)
    return {"cuda": torch.cuda, "xpu": getattr(torch, "xpu", None)}.get(kind)


def is_accel(kind) -> bool:
    return getattr(kind, "type", kind) in ("cuda", "xpu")


def resolve_device_name(name: str = "auto") -> str:
    """'auto' -> cuda > xpu > cpu (honours CHESSNET_DEVICE); anything else is returned unchanged."""
    return accel_type() if name == "auto" else name


def device_count(kind=None) -> int:
    m = _mod(kind or accel_type())
    return int(m.device_count()) if m is not None else 0


def set_device(dev) -> None:
    """dev: torch.device with an index (or int index for the current accel type)."""
    if isinstance(dev, int):
        kind, idx = accel_type(), dev
    else:
        kind, idx = dev.type, dev.index
    m = _mod(kind)
    if m is not None:
        m.set_device(idx if idx is not None else 0)


def device_name(dev) -> str:
    m = _mod(dev)
    if m is None:
        return "n/a"
    d = torch.device(dev)
    return m.get_device_name(d.index if d.index is not None else m.current_device())


def max_memory_allocated(dev) -> float:
    m = _mod(dev)
    return float(m.max_memory_allocated(dev)) if m is not None else 0.0


def reset_peak_memory_stats(dev) -> None:
    m = _mod(dev)
    if m is not None:
        m.reset_peak_memory_stats(dev)


def synchronize(dev) -> None:
    m = _mod(dev)
    if m is not None:
        m.synchronize(dev)


def manual_seed_all(seed: int) -> None:
    for kind in ("cuda", "xpu"):
        m = _mod(kind)
        if m is not None and m.is_available():
            m.manual_seed_all(seed)


def get_rng_state(dev):
    """Accelerator RNG state tensor, or None on cpu / if unavailable."""
    m = _mod(dev)
    if m is None:
        return None
    try:
        return m.get_rng_state(dev)
    except Exception:
        return None


def set_rng_state(dev, state) -> None:
    m = _mod(dev)
    if m is not None and state is not None:
        m.set_rng_state(state.cpu(), dev)


def dist_backend(kind=None) -> str:
    return {"cuda": "nccl", "xpu": "xccl"}.get(getattr(kind, "type", kind) or accel_type(), "gloo")


def stream_module(kind):
    """Module providing Stream / Event / stream() / current_stream() for the prefetch path."""
    return _mod(kind)


def autocast_device_type(kind) -> str:
    return getattr(kind, "type", kind)


def fused_adamw_ok(kind) -> bool:
    """CUDA: yes. XPU: worth trying (caller falls back to foreach if construction raises)."""
    return getattr(kind, "type", kind) in ("cuda", "xpu")
