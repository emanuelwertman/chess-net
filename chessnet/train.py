"""Training entry point: ``python -m chessnet.train --config CFG [--set k=v ...] [--no-resume]``.

Single process or ``torchrun`` (DDP). Everything in the hot loop is GPU tensor ops; host syncs
(``.item()``) happen only on log steps (every ``train.log_every``).

torch.compile + DDP ordering: the *DDP-wrapped* module is compiled (``torch.compile(DDP(raw))``),
which is the pattern PyTorch documents; dynamo's DDPOptimizer then splits the graph at bucket
boundaries so gradient all-reduce overlaps with backward. Compiling before wrapping would produce a
single backward graph and defer all communication to its end. ``dynamic=False`` makes the (constant,
drop_last) batch dimension static. ``static_graph`` is OFF by default (``train.ddp_static_graph``)
because its interaction with compiled DDP could not be verified without GPUs; flip it on to test.
Eval / EMA / checkpoints always use the raw (uncompiled, unwrapped) module, so no ``_orig_mod.`` /
``module.`` prefixes ever reach disk.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
import random
import signal
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from . import device as dv
from .config import load_config, save_config
from .data import PackedDataset, make_targets
from .encoding import unpack_planes
from .model import build_model, count_params, strip_state_dict_prefixes


# ----------------------------------------------------------------------------- helpers
class EMA:
    """fp32 shadow copy of a module (params + buffers)."""

    def __init__(self, module: torch.nn.Module, decay: float):
        self.decay = float(decay)
        self.module = copy.deepcopy(module).float().eval().requires_grad_(False)
        self.updates = 0
        self._src_p = list(module.parameters())
        self._dst_p = list(self.module.parameters())
        self._src_b = list(module.buffers())
        self._dst_b = list(self.module.buffers())

    @torch.no_grad()
    def update(self, every: int = 1) -> None:
        self.updates += every
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))  # warm-up for short runs
        torch._foreach_lerp_(self._dst_p, self._src_p, 1.0 - d ** every)
        for dst, src in zip(self._dst_b, self._src_b):
            dst.copy_(src)

    def state_dict(self) -> dict:
        return {"module": self.module.state_dict(), "updates": self.updates}

    def load_state_dict(self, sd: dict) -> None:
        self.module.load_state_dict(strip_state_dict_prefixes(sd["module"]))
        self.updates = sd.get("updates", 0)


def atomic_save(obj, path: str) -> None:
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def lr_at(step: int, tc: dict) -> float:
    w, total = tc["warmup_steps"], tc["total_steps"]
    if w > 0 and step < w:
        return tc["lr"] * (step + 1) / w
    prog = min(max((step - w) / max(total - w, 1), 0.0), 1.0)
    return tc["min_lr"] + 0.5 * (tc["lr"] - tc["min_lr"]) * (1.0 + math.cos(math.pi * prog))


def make_optimizer(model: torch.nn.Module, tc: dict, kind):
    """kind: device type ('cuda'|'xpu'|'cpu'); a bool is accepted for old callers (True = cuda)."""
    if isinstance(kind, bool):
        kind = "cuda" if kind else "cpu"
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    groups = [{"params": decay, "weight_decay": tc["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}]
    name = tc["optimizer"].lower()
    if name == "adamw":
        want_fused = dv.fused_adamw_ok(kind) and (kind == "cuda" or bool(tc.get("fused_adamw", True)))
        if want_fused:
            try:
                return torch.optim.AdamW(groups, lr=tc["lr"], betas=(0.9, 0.98), eps=1e-8, fused=True)
            except Exception as e:
                if kind == "cuda":
                    raise
                print(f"[optim] fused AdamW unavailable on {kind} ({e}); using foreach", flush=True)
        return torch.optim.AdamW(groups, lr=tc["lr"], betas=(0.9, 0.98), eps=1e-8, foreach=True)
    if name == "sgd":
        return torch.optim.SGD(groups, lr=tc["lr"], momentum=tc["momentum"], nesterov=True)
    raise ValueError(f"unknown optimizer {tc['optimizer']}")


def compute_losses(p, v, batch, tc):
    """Returns (policy_loss_vec[B], value_loss_vec[B], value_mask[B], correct[B]) all float32/bool."""
    pl = F.cross_entropy(p.float(), batch["move"], label_smoothing=tc["label_smoothing"], reduction="none")
    target, mask = make_targets(batch, tc["result_weight"], tc["draw_scale"])
    vl = -(target * F.log_softmax(v.float(), dim=-1)).sum(-1)
    correct = (p.argmax(dim=1) == batch["move"]).float()
    return pl, vl, mask, correct


def prep_input(batch, channels_last: bool):
    x = unpack_planes(batch["bb"], batch["meta"])
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    return x


def train_step(fmodel, raw, opt, scaler, batch, tc, amp_ctx, channels_last, device):
    """One optimisation step (no host syncs). Returns (loss, pl, vl, correct_mean, gnorm) tensors."""
    x = prep_input(batch, channels_last)
    with amp_ctx():
        p, v = fmodel(x)
    pl_vec, vl_vec, mask, correct = compute_losses(p, v, batch, tc)
    pl = pl_vec.mean()
    m = mask.float()
    vl = (vl_vec * m).sum() / m.sum().clamp(min=1.0)
    loss = pl + tc["value_weight"] * vl
    opt.zero_grad(set_to_none=True)
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
    else:
        loss.backward()
    if tc["grad_clip"] and tc["grad_clip"] > 0:
        gnorm = torch.nn.utils.clip_grad_norm_(raw.parameters(), tc["grad_clip"])
    else:
        gnorm = torch.zeros((), device=device)
    if scaler is not None:
        scaler.step(opt)
        scaler.update()
    else:
        opt.step()
    return loss, pl, vl, correct.mean(), gnorm


def make_amp_ctx(kind: str, amp_dtype):
    """Autocast factory for device type ``kind`` (disabled on cpu / fp32)."""
    if kind != "cpu" and amp_dtype is not None:
        return lambda: torch.autocast(device_type=kind, dtype=amp_dtype)
    return lambda: torch.autocast(device_type="cpu", enabled=False)


def compile_mode_for(tc: dict, kind: str) -> str:
    """max-autotune* explodes the inductor cache on XPU, so xpu has its own mode key."""
    return tc.get("compile_mode_xpu", "default") if kind == "xpu" else tc["compile_mode"]


def wrap_ddp(raw, tc, kind: str, local_rank: int, bucket_mb=None):
    from torch.nn.parallel import DistributedDataParallel as DDP
    return DDP(raw, device_ids=[local_rank] if kind != "cpu" else None, gradient_as_bucket_view=True,
               static_graph=bool(tc["ddp_static_graph"]),
               bucket_cap_mb=float(bucket_mb if bucket_mb is not None else tc["ddp_bucket_mb"]))


@torch.inference_mode()
def evaluate(module, ds, tc, device, amp_ctx, channels_last, distributed):
    """Global (all-rank) val metrics for one module. Returns dict."""
    # The raw module is shared with the (compiled/DDP) training model: always restore its mode.
    was_training = module.training
    module.eval()
    acc = torch.zeros(5, dtype=torch.float64, device=device)  # pl_sum, vl_sum, v_count, correct, count
    bs = min(int(tc["batch_size"]), len(ds))
    try:
        for batch in ds.epoch_batches(bs, shuffle=False, drop_last=False):
            x = prep_input(batch, channels_last)
            with amp_ctx():
                p, v = module(x)
            pl, vl, mask, correct = compute_losses(p, v, batch, tc)
            m = mask.float()
            acc += torch.stack([pl.sum(), (vl * m).sum(), m.sum(), correct.sum(),
                                torch.tensor(float(pl.numel()), device=device)]).double()
    finally:
        module.train(was_training)
    if distributed:
        dist.all_reduce(acc)
    pl_sum, vl_sum, vc, corr, cnt = acc.tolist()
    pol, val = pl_sum / max(cnt, 1), vl_sum / max(vc, 1)
    return {"loss": pol + tc["value_weight"] * val, "policy_loss": pol, "value_loss": val,
            "policy_acc": corr / max(cnt, 1), "n": int(cnt)}


_ARCH_KEYS = ("blocks", "channels", "se_ratio", "value_channels", "value_hidden")


def load_init_weights(path: str, raw: torch.nn.Module, mc: dict, log=print) -> str:
    """Load model weights from an export (``state_dict`` + ``model_config``) or a training checkpoint
    (``model`` / ``ema`` + ``config``) into ``raw``. A checkpoint's EMA weights are preferred (that is what an
    export holds). Raises ValueError if the architecture differs from ``mc``. Returns a short description."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "state_dict" in ck:
        sd, src_cfg, what = ck["state_dict"], ck.get("model_config"), "export"
    elif "model" in ck:
        ema = ck.get("ema")
        use_ema = isinstance(ema, dict) and ema.get("module") is not None
        sd = ema["module"] if use_ema else ck["model"]
        src_cfg = (ck.get("config") or {}).get("model")
        what = "checkpoint (EMA weights)" if use_ema else "checkpoint (raw weights)"
    else:
        raise ValueError(f"{path}: neither an export (state_dict) nor a training checkpoint (model)")
    if src_cfg is not None:
        diff = {k: (src_cfg.get(k), mc.get(k)) for k in _ARCH_KEYS if src_cfg.get(k) != mc.get(k)}
        if diff:
            raise ValueError(f"init_from {path}: architecture differs from the config (file vs config): {diff}")
    try:
        raw.load_state_dict(strip_state_dict_prefixes(sd), strict=True)
    except RuntimeError as e:
        raise ValueError(f"init_from {path}: weights do not fit the configured model: {str(e)[:300]}") from e
    desc = f"{what} step {ck.get('step', '?')}"
    log(f"[init] weights from {path} ({desc})")
    return desc


# ----------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="+", action="extend", default=[], dest="overrides", metavar="k=v")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    rc, mc, dc, tc = cfg["run"], cfg["model"], cfg["data"], cfg["train"]

    # ---- distributed / device
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    kind = dv.accel_type()
    cuda = kind == "cuda"
    distributed = world > 1
    if kind != "cpu":
        idx = local_rank if distributed else 0
        dv.set_device(torch.device(kind, idx))
        device = torch.device(kind, idx)
    else:
        device = torch.device("cpu")
    if distributed:
        dist.init_process_group(dv.dist_backend(kind), timeout=datetime.timedelta(minutes=60))
    is_main = rank == 0
    log = (lambda *a: print(*a, flush=True)) if is_main else (lambda *a: None)
    if kind == "xpu" and "expandable_segments" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""):
        log("[warn] PYTORCH_CUDA_ALLOC_CONF has expandable_segments, which segfaults in XPU collectives; unset it")

    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[tc["amp_dtype"]]
    amp_on = kind != "cpu" and amp_dtype is not None
    amp_ctx = make_amp_ctx(kind, amp_dtype)
    scaler = torch.amp.GradScaler("cuda") if (cuda and amp_on and amp_dtype == torch.float16) else None
    channels_last = bool(tc["channels_last"]) and kind != "cpu"

    run_dir = os.path.join(rc["out_dir"], rc["name"])
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    latest_path, best_path = os.path.join(ckpt_dir, "latest.pt"), os.path.join(ckpt_dir, "best.pt")
    export_path = os.path.join(run_dir, "export.pt")
    if is_main:
        os.makedirs(ckpt_dir, exist_ok=True)
        save_config(cfg, run_dir)
        for m in ("DONE", "STOPPED_EARLY"):
            if os.path.exists(os.path.join(run_dir, m)):
                os.remove(os.path.join(run_dir, m))
    if distributed:
        dist.barrier()

    # ---- signals
    stop = {"flag": False}

    def _on_signal(signum, _frame):
        stop["flag"] = True

    old_handlers = {}
    try:
        for s in (signal.SIGUSR1, signal.SIGTERM):
            old_handlers[s] = signal.signal(s, _on_signal)
    except ValueError:  # not main thread
        pass

    try:
        return _run(cfg, args, device, kind, distributed, world, rank, local_rank, is_main, log,
                    amp_on, amp_ctx, scaler, channels_last, run_dir, latest_path, best_path,
                    export_path, stop)
    finally:
        for s, h in old_handlers.items():
            signal.signal(s, h)
        if distributed and dist.is_initialized():
            dist.destroy_process_group()


def _run(cfg, args, device, kind, distributed, world, rank, local_rank, is_main, log,
         amp_on, amp_ctx, scaler, channels_last, run_dir, latest_path, best_path, export_path, stop) -> int:
    rc, mc, dc, tc = cfg["run"], cfg["model"], cfg["data"], cfg["train"]
    t_start = time.time()
    torch.manual_seed(rc["seed"])
    np.random.seed(rc["seed"])
    random.seed(rc["seed"])

    # ---- model / data
    raw = build_model(mc).to(device)
    if channels_last:
        raw = raw.to(memory_format=torch.channels_last)
    n_params = count_params(raw)
    mp = dc["max_positions"]  # global cap across all ranks; split evenly
    train_ds = PackedDataset(dc["train_dirs"], device, dc["gpu_resident"],
                             None if mp is None else max(int(mp) // world, 1),
                             rank, world, seed=rc["seed"] + 1000 * rank,
                             prefetch_depth=dc["prefetch_depth"], log=log)
    val_ds = None
    if dc["val_dirs"]:
        mv = dc["max_val_positions"]  # global cap; split across ranks
        per_rank = None if mv is None else max(int(mv) // world, 1)
        val_ds = PackedDataset(dc["val_dirs"], device, dc["gpu_resident"], per_rank, rank, world,
                               seed=0, prefetch_depth=dc["prefetch_depth"], log=log)
    # fine-tuning start: only when this run has nothing to resume from (the run's own latest.pt wins)
    will_resume = not args.no_resume and os.path.exists(latest_path)
    if tc.get("init_from") and not will_resume:
        load_init_weights(tc["init_from"], raw, mc, log)  # before the EMA copy, so EMA starts from the same weights
    elif tc.get("init_from"):
        log(f"[init] {latest_path} exists: resuming it; train.init_from={tc['init_from']} ignored")
    ema = EMA(raw, tc["ema_decay"]) if tc["ema_decay"] and tc["ema_decay"] > 0 else None
    opt = make_optimizer(raw, tc, kind)

    # ---- resume
    step, best_val, last_epoch = 0, float("inf"), 0
    if will_resume:
        ck = torch.load(latest_path, map_location=device, weights_only=False)
        raw.load_state_dict(strip_state_dict_prefixes(ck["model"]))
        if ema is not None and ck.get("ema") is not None:
            ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["optimizer"])
        if scaler is not None and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        step, best_val = int(ck["step"]), ck.get("best_val", float("inf"))
        train_ds.epoch = int(ck.get("epoch", 0))
        train_ds.batch_idx = int(ck.get("batch_idx", 0))
        ck_layout = (ck.get("world_size"), ck.get("batch_size"))
        if ck_layout != (world, int(tc["batch_size"])):
            # different GPU count / per-GPU batch (e.g. a 1-card run handed to 8 cards): the rank-local
            # data and its batch positions differ, so continue with a fresh shuffle of a new epoch.
            log(f"[resume] layout changed {ck_layout} -> {(world, int(tc['batch_size']))}: "
                f"starting a fresh shuffle (epoch {train_ds.epoch + 1})")
            train_ds.epoch, train_ds.batch_idx = train_ds.epoch + 1, 0
        rs = ck.get("rng", {})
        try:
            if "torch" in rs:
                torch.set_rng_state(rs["torch"].cpu())
            acc_rs = rs.get("accel", rs.get("cuda") if kind == "cuda" else None)  # old ckpts: "cuda"
            if acc_rs is not None and kind != "cpu":
                dv.set_rng_state(device, acc_rs)
            if "numpy" in rs:
                np.random.set_state(rs["numpy"])
            if "python" in rs:
                random.setstate(rs["python"])
        except Exception as e:  # RNG restore is best-effort
            log(f"[resume] could not restore RNG: {e}")
        log(f"[resume] {latest_path}: step {step}, epoch {train_ds.epoch}, batch {train_ds.batch_idx}")
        del ck

    # ---- DDP + compile (see module docstring)
    fmodel = raw
    if distributed:
        fmodel = wrap_ddp(raw, tc, kind, local_rank)
    compiled = False
    cmode = compile_mode_for(tc, kind)
    if tc["compile"] and kind != "cpu":
        fmodel = torch.compile(fmodel, mode=cmode, dynamic=False)
        compiled = True

    total = int(tc["total_steps"])
    bs = int(tc["batch_size"])
    log_every = int(tc["log_every"])
    log("=" * 78)
    log(f"device={device} accel={kind} gpu={dv.device_name(device)} world_size={world} "
        f"torch={torch.__version__}")
    log(f"run_dir={run_dir} params={n_params:,} blocks={mc['blocks']} channels={mc['channels']} "
        f"se_ratio={mc['se_ratio']}")
    log(f"train positions/rank={len(train_ds):,} val positions/rank={len(val_ds) if val_ds else 0:,} "
        f"batch/gpu={bs} effective_batch={bs * world} total_steps={total} start_step={step}")
    log(f"amp={'bf16' if amp_on and not scaler else 'fp16' if scaler else 'fp32'} compile={compiled} "
        f"mode={cmode if compiled else '-'} channels_last={channels_last} "
        f"ema={tc['ema_decay'] if ema else 'off'} gpu_resident={train_ds.gpu_resident}")
    log("=" * 78)

    tb = None
    if is_main and rc["tensorboard"]:
        try:
            from torch.utils.tensorboard import SummaryWriter
            tb = SummaryWriter(os.path.join(run_dir, "tb"))
        except Exception as e:
            log(f"[tb] tensorboard unavailable: {e}")
    metrics_f = open(os.path.join(run_dir, "metrics.jsonl"), "a") if is_main else None

    def emit(rec: dict):
        if metrics_f is not None:
            metrics_f.write(json.dumps(rec) + "\n")
            metrics_f.flush()
        if tb is not None:
            for k, v in rec.items():
                if isinstance(v, (int, float)) and k not in ("step", "time"):
                    tb.add_scalar(k, v, rec["step"])

    def save_latest():
        if not is_main:
            return
        atomic_save({
            "model": raw.state_dict(), "ema": ema.state_dict() if ema else None,
            "optimizer": opt.state_dict(), "scaler": scaler.state_dict() if scaler else None,
            "step": step, "epoch": train_ds.epoch,
            "batch_idx": train_ds.batch_idx, "best_val": best_val, "config": cfg,
            "world_size": world, "batch_size": int(tc["batch_size"]),
            "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                    "python": random.getstate(),
                    "accel": dv.get_rng_state(device) if kind != "cpu" else None},
        }, latest_path)

    def save_export(path=None):
        if not is_main:
            return
        src = ema.module if ema else raw
        sd = {k: v.detach().cpu() for k, v in src.state_dict().items()}
        path = path or export_path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        atomic_save({"model_config": cfg["model"], "state_dict": sd, "step": step}, path)

    export_every = int(tc.get("export_every") or 0)
    def snapshot_path(s_):  # numbered snapshots for testing/comparing the model during training
        return os.path.join(run_dir, "exports", f"step_{s_:07d}.pt")

    def run_val():
        nonlocal best_val
        res = {}
        res["raw"] = evaluate(raw, val_ds, tc, device, amp_ctx, channels_last, distributed)
        if ema is not None:
            res["ema"] = evaluate(ema.module, val_ds, tc, device, amp_ctx, channels_last, distributed)
        main_res = res.get("ema", res["raw"])
        if is_main:
            rec = {"step": step, "time": time.time() - t_start}
            for k, r in res.items():
                for m, val in r.items():
                    rec[f"val_{k}/{m}"] = val
            emit(rec)
            log(f"[val] step {step} " + " | ".join(
                f"{k}: loss {r['loss']:.4f} pol {r['policy_loss']:.4f} val {r['value_loss']:.4f} "
                f"acc {r['policy_acc']:.4f}" for k, r in res.items()))
        if main_res["loss"] < best_val:
            best_val = main_res["loss"]
            if is_main:
                save_latest()  # keep latest consistent, then copy as best
                atomic_save({"model": raw.state_dict(), "ema": ema.state_dict() if ema else None,
                             "step": step, "val": main_res, "config": cfg}, best_path)
                save_export()

    # ---- train loop
    train_it = train_ds.infinite_batches(bs)
    acc = torch.zeros(5, device=device)  # loss, policy, value, acc, gnorm
    last_log_step, last_log_t = step, time.time()
    last_ckpt_t = time.time()
    first_interval = True
    stopped_early = False
    max_s = None if tc["max_hours"] is None else float(tc["max_hours"]) * 3600.0
    fmodel.train()

    while step < total:
        batch = next(train_it)
        lr = lr_at(step, tc)
        for g in opt.param_groups:
            g["lr"] = lr
        loss, pl, vl, corr_m, gnorm = train_step(fmodel, raw, opt, scaler, batch, tc, amp_ctx,
                                                 channels_last, device)
        step += 1
        if ema is not None and step % int(tc["ema_every"]) == 0:
            ema.update(int(tc["ema_every"]))
        acc += torch.stack([loss.detach(), pl.detach(), vl.detach(), corr_m, gnorm.detach().float()])

        if step % log_every == 0 or step == total:
            n = step - last_log_step
            now = time.time()
            vec = torch.cat([acc / n, torch.tensor(
                [1.0 if (stop["flag"] or (max_s is not None and now - t_start > max_s)) else 0.0],
                device=device)])
            if distributed:
                dist.all_reduce(vec)  # sum; metrics divided by world below, flag = any
            vals = vec.tolist()  # the one host sync per log interval
            metrics = [x_ / world for x_ in vals[:5]]
            want_stop = vals[5] > 0
            acc.zero_()
            dt = time.time() - last_log_t
            pps = n * bs * world / max(dt, 1e-9)
            eta = (total - step) * dt / max(n, 1)
            mem = dv.max_memory_allocated(device) / 2**30
            if is_main:
                rec = {"step": step, "time": now - t_start, "loss": metrics[0], "policy_loss": metrics[1],
                       "value_loss": metrics[2], "policy_acc": metrics[3], "grad_norm": metrics[4],
                       "lr": lr, "pos_per_s": pps, "gpu_mem_gb": mem, "epoch": train_ds.epoch}
                emit(rec)
                log(f"step {step}/{total} loss {metrics[0]:.4f} pol {metrics[1]:.4f} val {metrics[2]:.4f} "
                    f"acc {metrics[3]:.3f} gn {metrics[4]:.2f} lr {lr:.2e} {pps:,.0f} pos/s "
                    f"mem {mem:.1f}G eta {datetime.timedelta(seconds=int(eta))}"
                    + (" (incl. compile/warmup)" if first_interval else ""))
            first_interval = False
            last_log_step, last_log_t = step, time.time()
            if want_stop and step < total:
                stopped_early = True
            elif is_main and time.time() - last_ckpt_t > tc["ckpt_every_minutes"] * 60:
                save_latest()
                last_ckpt_t = time.time()
                last_log_t = time.time()

        if val_ds is not None and step % int(tc["val_every"]) == 0 and step < total and not stopped_early:
            run_val()
            last_log_t = time.time()
        if export_every and step % export_every == 0 and step < total and not stopped_early:
            save_export(snapshot_path(step))
            last_log_t = time.time()
        if stopped_early:
            break

    if stopped_early:
        log(f"[stop] graceful stop at step {step}; saving")
        save_latest()
        if is_main:
            open(os.path.join(run_dir, "STOPPED_EARLY"), "w").close()
    else:
        if val_ds is not None:
            run_val()
        save_latest()
        save_export()
        if export_every:
            save_export(snapshot_path(step))
        if is_main:
            p_ = os.path.join(run_dir, "STOPPED_EARLY")
            if os.path.exists(p_):
                os.remove(p_)
            open(os.path.join(run_dir, "DONE"), "w").close()
        log(f"[done] step {step}; export at {export_path}")
    if distributed:
        dist.barrier()
    if metrics_f is not None:
        metrics_f.close()
    if tb is not None:
        tb.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
