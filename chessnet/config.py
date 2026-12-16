"""YAML config with defaults, dotted overrides and environment-variable expansion."""
from __future__ import annotations

import copy
import os

import yaml

DEFAULTS: dict = {
    "run": {"name": "run", "out_dir": "runs", "seed": 42, "tensorboard": False},
    "model": {"blocks": 20, "channels": 256, "se_ratio": 4, "value_channels": 32, "value_hidden": 128},
    # max_positions / max_val_positions are GLOBAL caps across all ranks (per rank = cap // world_size),
    # applied as uniform random subsampling over all shards. null = use everything.
    # train_dirs / val_dirs items are a path or {dir: PATH, max_positions: N} (per-source global cap, applied
    # before the overall max_positions) for mixing sources, e.g. all self-play rows + a capped eval-DB subset.
    "data": {"train_dirs": [], "val_dirs": [], "gpu_resident": True, "max_positions": None,
             "max_val_positions": 500000, "prefetch_depth": 3},
    "train": {
        "batch_size": 4096, "total_steps": 200000, "optimizer": "adamw", "lr": 1.0e-3, "min_lr": 1.0e-5,
        "warmup_steps": 2000, "weight_decay": 1.0e-2, "momentum": 0.9, "grad_clip": 1.0,
        "value_weight": 1.0, "result_weight": 0.5, "draw_scale": 0.5, "label_smoothing": 0.0,
        "ema_decay": 0.999, "ema_every": 1, "amp_dtype": "bf16",
        "compile": True, "compile_mode": "max-autotune-no-cudagraphs", "channels_last": True,
        # XPU: max-autotune* explodes the inductor cache, so xpu uses its own mode.
        "compile_mode_xpu": "default",
        "ddp_static_graph": False, "ddp_bucket_mb": 25,  # 25 = PyTorch default (bucket_cap_mb)
        "fused_adamw": True,  # xpu only: try fused AdamW, fall back to foreach if it raises
        "log_every": 100, "val_every": 5000, "ckpt_every_minutes": 15, "export_every": 25000, "max_hours": None,
        # fine-tuning: initialise weights (and EMA) from an export.pt or checkpoint; fresh optimizer + schedule.
        # Ignored once the run's own checkpoints/latest.pt exists (resume wins).
        "init_from": None,
    },
}


def _expand(x):
    if isinstance(x, str):
        return os.path.expandvars(x)
    if isinstance(x, dict):
        return {k: _expand(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_expand(v) for v in x]
    return x


def _merge(base: dict, new: dict, where: str = "") -> dict:
    for k, v in new.items():
        if k not in base:
            raise KeyError(f"unknown config key '{where}{k}'")
        if isinstance(base[k], dict) and isinstance(v, dict):
            _merge(base[k], v, where + k + ".")
        else:
            base[k] = v
    return base


def load_config(path, overrides=None) -> dict:
    """Defaults < YAML file < dotted overrides ('train.lr=3e-4'); env vars expanded in strings."""
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path) as f:
            _merge(cfg, yaml.safe_load(f) or {})
    for o in overrides or []:
        if "=" not in o:
            raise ValueError(f"override must look like a.b=value, got {o!r}")
        key, val = o.split("=", 1)
        parts = key.strip().split(".")
        d = cfg
        for p in parts[:-1]:
            if p not in d or not isinstance(d[p], dict):
                raise KeyError(f"unknown config key '{key}'")
            d = d[p]
        if parts[-1] not in d:
            raise KeyError(f"unknown config key '{key}'")
        d[parts[-1]] = yaml.safe_load(val)
    cfg = _expand(cfg)
    for k in ("train_dirs", "val_dirs"):
        if isinstance(cfg["data"][k], str):
            cfg["data"][k] = [cfg["data"][k]]
    return cfg


def save_config(cfg: dict, run_dir) -> None:
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
