"""Staff-owned training loop: `fit` (epoch cap and time cap) and `predict`.

A fit stops at the epoch cap (windows seen), at the time cap or by early stopping. The time clock
starts before `config()` and covers `build_model`, synthetic generation, collation, steps and
validation; loading the task arrays into memory is excluded. The learning-rate schedule is a function
of the training progress (the larger of the epoch and time fractions, or steps / max_steps in replay
mode). Model selection uses WQL in z-units on a
fixed validation subset (chosen with seed 0, the same for every team).

Optional hooks and switches (docs/api.md, docs/cookbook.md):
- `augment(batch, rng, progress)` transforms real training batches (never synthetic, validation or
  test batches); the result must keep the batch type and consistent shapes and masks.
- `train_step(model, batch, optimizer, loss_fn, progress) -> float` replaces the default step. The
  batch is on the device; `loss_fn(pred, batch)` is the loss the default step would use. The step must call `optimizer.step()` itself. The loop still owns the clock, the
  learning rate, EMA, validation, early stopping and the budget soft stop, and counts one step per call.
  It does not autocast (custom steps run in fp32 unless they autocast themselves), does not clip
  gradients, and refuses `grad_accum` > 1 together with a custom step.
- cfg switches: `ema` (decay; validation and best.pt use the EMA weights), `grad_accum`
  (micro-batches per optimizer step; one step = one optimizer step).
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from . import __version__, store
from .api import GridBatch, ObsBatch, TaskSpec
from .submission import BudgetExceeded, StudentError, checked_config, load_submission, student_call
from .views import IrregularWindows, RegularWindows, pinball, pinball_sum

LOOP_DEFAULTS = dict(batch_size=32, lr=1e-3, weight_decay=0.01, grad_clip=1.0, amp=True, patience=10,
                     val_every_s=None, synthetic_ratio=0.0, synthetic_warmup=0.0, val_batch_size=256,
                     ema=0.0, grad_accum=1, max_epochs=None, val_per_epoch=1)
VAL_SUBSET = 4096
HARD_FACTOR = 1.2  # fit or predict longer than budget x this (plus 1 s) raises BudgetExceeded


# ------------------------------------------------------------------ helpers


def set_seed(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def default_optimizers(model: torch.nn.Module, cfg: dict):
    """AdamW, linear warmup to p = 0.05, cosine to 0.05x at p = 1 (p = budget progress)."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))

    def lr_mult(p: float) -> float:
        p = min(max(p, 0.0), 1.0)
        if p < 0.05:
            return 0.05 + 0.95 * p / 0.05
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (p - 0.05) / 0.95))

    return opt, lr_mult


def load_windows(task_dir, split: str, spec: TaskSpec, stats: dict):
    data = store.read_split(task_dir, split)
    if spec.regime == "regular":
        return RegularWindows.from_split(data, int(spec.context_length), int(spec.horizon), stats)
    return IrregularWindows(data, stats)


def make_batch(ws, idx, view: str, with_target: bool = True):
    if view == "grid":
        return ws.grid(idx, with_target)
    return ws.obs(idx, with_target)


def target_and_mask(batch):
    if isinstance(batch, GridBatch):
        return batch.target, batch.target_mask
    return batch.target, batch.q_mask


def expected_shape(batch, Q: int) -> tuple:
    if isinstance(batch, GridBatch):
        return (*batch.target_mask.shape, Q) if batch.target_mask is not None else None
    return (*batch.q_mask.shape, Q)


def batch_order(ws, bs: int, rng: np.random.Generator, view: str) -> list[np.ndarray]:
    """One epoch of batches. Obs view: shuffle, sort chunks of 50 batches by size, shuffle batches."""
    perm = rng.permutation(len(ws))
    if view == "obs":
        sizes = ws.sizes()
        chunk = bs * 50
        perm = np.concatenate([c[np.argsort(sizes[c], kind="stable")] for c in np.array_split(perm, max(1, math.ceil(len(perm) / chunk)))])
    batches = [perm[i:i + bs] for i in range(0, len(perm), bs)]
    return [batches[i] for i in rng.permutation(len(batches))]


def count_params(model: torch.nn.Module) -> dict:
    return {"params": int(sum(p.numel() for p in model.parameters())),
            "trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad))}


def check_loop_cfg(cfg: dict) -> None:
    """Type and range checks of the loop switches (StudentError on a bad value)."""
    def num(k):
        v = cfg[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise StudentError(f"config['{k}'] must be a number, got {v!r}")
        return float(v)

    if not 0.0 <= num("ema") < 1.0:
        raise StudentError(f"config['ema'] must be 0 (off) or a decay in (0, 1), got {cfg['ema']!r}")
    ga = cfg["grad_accum"]
    if isinstance(ga, bool) or not isinstance(ga, int) or ga < 1:
        raise StudentError(f"config['grad_accum'] must be an int >= 1, got {ga!r}")
    if cfg["max_epochs"] is not None and not num("max_epochs") > 0:
        raise StudentError(f"config['max_epochs'] must be None or a positive number, got {cfg['max_epochs']!r}")
    vpe = cfg["val_per_epoch"]
    if isinstance(vpe, bool) or not isinstance(vpe, int) or not 1 <= vpe <= 20:
        raise StudentError(f"config['val_per_epoch'] must be an int in 1..20, got {vpe!r}")




def check_augmented(out, orig, n_channels: int):
    """An augmented batch must keep the type, consistent shapes, bool masks and a target."""
    if type(out) is not type(orig):
        raise StudentError(f"augment must return a {type(orig).__name__}, got {type(out).__name__}")
    def t(name):
        v = getattr(out, name)
        if not torch.is_tensor(v):
            raise StudentError(f"augment returned a batch whose '{name}' is not a Tensor")
        return v
    if isinstance(out, ObsBatch):
        ctx = [t(n) for n in ("ctx_t", "ctx_c", "ctx_v", "ctx_mask")]
        qs = [t(n) for n in ("q_t", "q_c", "q_mask", "target")]
        masks, chans, vals = (ctx[3], qs[2]), (ctx[1], qs[1]), (ctx[0], ctx[2], qs[0], qs[3])
        ok = (len({tuple(x.shape) for x in ctx}) == 1 and len({tuple(x.shape) for x in qs}) == 1
              and ctx[0].dim() == 2 and qs[0].dim() == 2 and ctx[0].shape[0] == qs[0].shape[0])
    else:
        x, m, y, ym = (t(n) for n in ("x", "mask", "target", "target_mask"))
        masks, chans, vals = (m, ym), (), (x, y)
        ok = (x.shape == m.shape and y.shape == ym.shape and x.dim() == 3 and y.dim() == 3
              and x.shape[0] == y.shape[0] and x.shape[2] == y.shape[2] == n_channels
              and y.shape[1] == orig.target.shape[1])
    if not ok:
        raise StudentError("augment returned a batch with inconsistent shapes")
    if any(mk.dtype != torch.bool for mk in masks):
        raise StudentError("augment must keep the masks bool")
    for c in chans:
        if c.dtype not in (torch.int64, torch.int32) or (c.numel() and (int(c.min()) < 0 or int(c.max()) >= n_channels)):
            raise StudentError("augment must keep channel indices integer and in [0, n_channels)")
    if not all(bool(torch.isfinite(v).all()) for v in vals):
        raise StudentError("augment produced NaN or inf")


class _Clock:
    def __init__(self):
        self.t0 = time.monotonic()

    def elapsed(self) -> float:
        return time.monotonic() - self.t0


def native_bf16(dev) -> bool:
    """bf16 autocast only on GPUs with native bf16 (compute capability >= 8.0, Ampere and later).

    `torch.cuda.is_bf16_supported()` also returns True on older GPUs through emulation, where cuBLAS
    batched GEMMs refuse bf16 (CUBLAS_STATUS_NOT_SUPPORTED, seen on the course runner's GTX 960, sm_52).
    There `amp=True` falls back to fp32; predict_info records the `amp` actually used.
    """
    dev = torch.device(dev)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(dev)[0] >= 8


def _forward(model, batch, device, use_amp: bool):
    batch = batch.to(device)
    if use_amp:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch)
    else:
        out = model(batch)
    return batch, out


def _check_out(out, batch, Q: int):
    if not torch.is_tensor(out):
        raise StudentError(f"forward must return a Tensor, got {type(out).__name__}")
    exp = expected_shape(batch, Q)
    if exp is not None and tuple(out.shape) != tuple(exp):
        raise StudentError(f"forward returned shape {tuple(out.shape)}, expected {exp}")


def evaluate(model, ws, idx, view, cfg, device, use_amp, levels) -> float:
    """WQL in z-units (pooled over all valid targets) on windows idx."""
    model.eval()
    tot, cnt = 0.0, 0.0
    bs = int(cfg["val_batch_size"])
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            batch = make_batch(ws, idx[i:i + bs], view)
            # Student code: an exception here is the team's error (exit 2), not an infra fault (exit 1).
            b, out = student_call("forward (validation)", _forward, model, batch, device, use_amp)
            _check_out(out, b, len(levels))
            y, m = target_and_mask(b)
            s, n = pinball_sum(out, y, m, levels)
            tot, cnt = tot + s, cnt + n
    model.train()
    return tot / max(cnt, 1.0)


# ------------------------------------------------------------------ fit


def fit(task_dir, code_dir, ckpt_dir, seed: int, budget_s: float | None = None, device: str = "cpu",
        max_steps: int | None = None, cfg_overrides: dict | None = None, tracker=None,
        max_epochs: float | None = None) -> dict:
    """Train the submission on task_dir within the budget; write best.pt and train_stats.json.

    The budget has two caps; training stops at whichever comes first. The epoch cap (`spec.max_epochs`
    passes over the training windows, counted in windows seen, synthetic ones included) is the budget
    that matters; the wall-time cap (`spec.train_budget_s`) only stops slow runs. `budget_s` and
    `max_epochs` override the spec (local runs only).

    `cfg_overrides` (local runs and sweeps only) are merged over config(task) and saved with the checkpoint.
    `tracker` (local runs only, tsarena.track.Tracker): receives the curves; it only observes."""
    task_dir, ckpt_dir = Path(task_dir), Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    spec = store.read_spec(task_dir)
    stats = store.read_stats(task_dir)
    train_ws = load_windows(task_dir, "train", spec, stats)
    val_ws = load_windows(task_dir, "val", spec, stats)
    budget = float(budget_s if budget_s is not None else spec.train_budget_s)
    rule_cap = max_epochs if max_epochs is not None else spec.max_epochs  # the task's cap (or a local override)
    levels = spec.quantile_levels
    Q = len(levels)
    dev = torch.device(device)
    set_seed(seed)

    clock = _Clock()  # budget starts here: import, config, build_model, everything after
    sub = load_submission(code_dir)
    cfg_student = checked_config(sub, spec)
    if cfg_overrides:
        cfg_student = json.loads(json.dumps({**cfg_student, **cfg_overrides}, sort_keys=True))
        if cfg_student.get("view") not in spec.views:
            raise StudentError(f"override view {cfg_student.get('view')!r} is not in {list(spec.views)}")
    cfg = {**LOOP_DEFAULTS, **cfg_student}
    check_loop_cfg(cfg)
    # a submission may train fewer epochs than the task's cap (config max_epochs), never more
    caps = [float(c) for c in (rule_cap, cfg["max_epochs"]) if c]
    epochs_cap = min(caps) if caps else None
    cap_windows = epochs_cap * len(train_ws) if epochs_cap else None
    view = cfg["view"]
    custom_step = sub.train_step is not None
    accum, ema = int(cfg["grad_accum"]), float(cfg["ema"])
    if custom_step and accum > 1:
        raise StudentError("grad_accum applies to the default step only; a custom train_step owns accumulation")
    torch.manual_seed(seed)
    model = student_call("build_model", sub.build_model, cfg_student, spec)
    if not isinstance(model, torch.nn.Module):
        raise StudentError("build_model must return a torch.nn.Module")
    model = model.to(dev)
    model.train()
    nparams = count_params(model)
    use_amp = bool(cfg["amp"]) and native_bf16(dev)
    if tracker is not None:
        tracker.start({"cfg": cfg_student, "regime": spec.regime, "budget_s": budget, "device": str(dev),
                       "max_steps": max_steps, "max_epochs": epochs_cap, **nparams})

    if nparams["trainable_params"] > 0:
        if sub.configure_optimizers is not None:
            res = student_call("configure_optimizers", sub.configure_optimizers, model, cfg_student)
            if not (isinstance(res, tuple) and len(res) == 2 and callable(res[1])):
                raise StudentError("configure_optimizers must return (optimizer, lr_multiplier)")
            opt, lr_mult = res
        else:
            opt, lr_mult = default_optimizers(model, cfg)
        base_lrs = [g["lr"] for g in opt.param_groups]
    else:
        opt = None
    base_loss = sub.loss or (lambda p, t, m: pinball(p, t, m, levels))

    def step_loss(pred, b):
        """The default step's loss on batch b (on the device): the student's loss or the pinball loss."""
        y, m = target_and_mask(b)
        return student_call("loss", base_loss, pred.float(), y, m)

    ema_model, ema_n = None, 0
    if ema > 0 and opt is not None:
        ema_model = student_call("copy.deepcopy(model) for EMA", copy.deepcopy, model)
        ema_model.requires_grad_(False)
    opt_steps = [0]
    if custom_step and opt is not None and hasattr(opt, "register_step_post_hook"):
        opt.register_step_post_hook(lambda *_: opt_steps.__setitem__(0, opt_steps[0] + 1))

    rng = np.random.default_rng(seed)
    syn_rng = np.random.default_rng([seed, 1])
    aug_rng = np.random.default_rng([seed, 2])
    syn_iter = None
    if sub.synthetic_batches is not None and (cfg["synthetic_ratio"] > 0 or cfg["synthetic_warmup"] > 0):
        syn_iter = iter(student_call("synthetic_batches", sub.synthetic_batches, cfg_student, spec, syn_rng))
    vrng = np.random.default_rng(0)
    val_idx = np.sort(vrng.permutation(len(val_ws))[:VAL_SUBSET])
    replay = max_steps is not None
    val_every_s = float(cfg["val_every_s"]) if cfg["val_every_s"] else None  # None: progress marks below
    # default cadence: val_per_epoch times per epoch of windows (default once, as in the papers, so patience counts
    # epochs) or after 1/20 of the time cap, whichever comes first, so a time cap that binds (slow hardware) still
    # gives about 20 validations
    val_windows = len(train_ws) / int(cfg["val_per_epoch"]) if cap_windows else None
    last_val_w = 0
    val_every_steps = max(1, int(max_steps) // 20) if replay else None
    bs = int(cfg["batch_size"])

    st = dict(windows_seen=0, steps_real=0, steps_syn=0, syn_time_s=0.0, val_time_s=0.0, epochs=0, skipped_steps=0,
              n_val=0, best_val_wql=float("inf"), best_step=0, stop_reason="", val_history=[])
    best_state = None
    ewma_step, val_est = 0.0, 0.0
    since_best = 0
    last_val_t = clock.elapsed()
    last_val_step = 0
    step = 0

    def progress() -> float:
        """Budget fraction used: the larger of the time and the epoch fractions (steps in replay mode)."""
        if replay:
            return step / max_steps
        p = clock.elapsed() / budget
        return max(p, st["windows_seen"] / cap_windows) if cap_windows else p

    # tracking (local only): running sums since the last logged row; no effect on training
    trk = {"loss": None, "n": 0, "syn": 0, "steps": 0, "t": clock.elapsed()}
    log_every_s = max(0.5, budget / 200)
    log_every_steps = max(1, int(max_steps) // 200) if replay else None

    def trk_row(phase: str, **extra) -> None:
        now = clock.elapsed()
        row = {"step": step, "time_s": round(now, 3), "phase": phase,
               "lr": opt.param_groups[0]["lr"] if opt is not None else None, **extra}
        if phase == "train":
            row.update(train_loss=float(trk["loss"]) / trk["n"] if trk["n"] else None,
                       steps_per_s=trk["steps"] / max(now - trk["t"], 1e-9),
                       synthetic_share=trk["syn"] / trk["steps"] if trk["steps"] else None)
            if dev.type == "cuda":
                row["mem_mb"] = round(torch.cuda.max_memory_allocated(dev) / 2**20, 1)
            trk.update(loss=None, n=0, syn=0, steps=0, t=now)
        tracker.log(row)

    def trk_loss(v) -> None:
        """Accumulate a finite loss (tensor or float) without forcing a device sync."""
        v = v.detach().float() if torch.is_tensor(v) else float(v)
        trk["loss"] = v if trk["loss"] is None else trk["loss"] + v
        trk["n"] += 1

    def do_val(counts: bool = True):
        """Validate and keep the best checkpoint. `counts`: the validation counts toward patience (epoch
        cadence); the time fallback's validations never do, so patience counts epochs on any hardware."""
        nonlocal val_est, since_best, best_state, last_val_t, last_val_step, last_val_w
        t = time.monotonic()
        eval_model = ema_model if ema_model is not None else model
        w = evaluate(eval_model, val_ws, val_idx, view, cfg, dev, use_amp, levels)
        dt = time.monotonic() - t
        val_est = dt if st["n_val"] == 0 else 0.5 * val_est + 0.5 * dt
        st["val_time_s"] += dt
        st["n_val"] += 1
        st["val_history"].append([step, round(clock.elapsed(), 3), w])
        last_val_t, last_val_step = clock.elapsed(), step
        if counts:
            last_val_w = st["windows_seen"]
        if not math.isfinite(w):
            since_best += int(counts)
            return
        if w < st["best_val_wql"] - 1e-6 or best_state is None:
            st["best_val_wql"], st["best_step"] = w, step
            best_state = {k: v.detach().to("cpu").clone() for k, v in eval_model.state_dict().items()}
            torch.save({"state_dict": best_state, "cfg": cfg_student, "tsarena_version": __version__, "step": step},
                       ckpt_dir / "best.pt")
            since_best = 0
        else:
            since_best += int(counts)
        if tracker is not None:
            trk_row("val", val_wql=w, best_val_wql=st["best_val_wql"])

    def ema_update():
        nonlocal ema_n
        d = min(ema, (1.0 + ema_n) / (10.0 + ema_n))  # short warm-up so early validations are meaningful
        ema_n += 1
        with torch.no_grad():
            for e, v in zip(ema_model.state_dict().values(), model.state_dict().values()):
                if e.dtype.is_floating_point:
                    e.mul_(d).add_(v.detach().to(e.dtype), alpha=1.0 - d)
                else:
                    e.copy_(v)

    def micro_step(batch) -> bool:
        """Forward and backward one micro-batch into the accumulated gradients; False if non-finite."""
        b, out = student_call("forward", _forward, model, batch, dev, use_amp)
        _check_out(out, b, Q)
        loss = step_loss(out, b)
        if not torch.isfinite(loss):
            return False
        if tracker is not None:
            trk_loss(loss)
        student_call("backward", (loss / accum).backward)
        return True

    stop = ""
    if opt is None:
        stop = "no_trainable_params"
    micro = 0
    if opt is not None:
        opt.zero_grad(set_to_none=True)
    while not stop:
        step_at_epoch = step
        for idx in batch_order(train_ws, bs, rng, view):
            if micro == 0:
                if replay and step >= max_steps:
                    stop = "max_steps"; break
                if not replay and cap_windows and st["windows_seen"] >= cap_windows:
                    stop = "epochs"; break
                if not replay and clock.elapsed() + 1.5 * ewma_step + val_est > budget:
                    stop = "budget"; break
                t_step = time.monotonic()
                p = progress()
                for g, lr0 in zip(opt.param_groups, base_lrs):
                    g["lr"] = lr0 * float(student_call("lr_multiplier", lr_mult, p))
            synthetic = syn_iter is not None and (p < cfg["synthetic_warmup"] or rng.random() < cfg["synthetic_ratio"])
            if synthetic:
                ts = time.monotonic()
                batch = student_call("synthetic_batches", next, syn_iter)
                if not isinstance(batch, (GridBatch if view == "grid" else ObsBatch)):
                    raise StudentError(f"synthetic_batches must yield {'GridBatch' if view == 'grid' else 'ObsBatch'}")
                st["syn_time_s"] += time.monotonic() - ts
            else:
                batch = make_batch(train_ws, idx, view)
                if sub.augment is not None:
                    aug = student_call("augment", sub.augment, batch, aug_rng, p)
                    check_augmented(aug, batch, spec.n_channels)
                    batch = aug
            y, m = target_and_mask(batch)
            if y is None or not bool(m.any()):
                continue
            st["windows_seen"] += int(y.shape[0])
            if custom_step:
                b = batch.to(dev)
                val = student_call("train_step", sub.train_step, model, b, opt, step_loss, p)
                try:
                    val = float(val)
                except (TypeError, ValueError, RuntimeError) as e:
                    raise StudentError(f"train_step must return a float loss, got {type(val).__name__}") from e
                finite, done = math.isfinite(val), True
                if tracker is not None and finite:
                    trk_loss(val)
            else:
                finite = micro_step(batch)
                micro = micro + 1 if finite else 0
                done = not finite or micro >= accum
                if finite and done:
                    if cfg["grad_clip"]:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
                    opt.step()
                    micro = 0
                if done:
                    opt.zero_grad(set_to_none=True)
            if not finite:
                st["skipped_steps"] += 1
                if step >= 20 and st["skipped_steps"] > 0.05 * (step + 1):
                    raise StudentError(f"non-finite loss in {st['skipped_steps']} of {step + 1} steps")
            if not done:
                continue
            if ema_model is not None and finite:
                ema_update()
            step += 1
            st["steps_syn" if synthetic else "steps_real"] += 1
            dt = time.monotonic() - t_step
            ewma_step = dt if step == 1 else 0.9 * ewma_step + 0.1 * dt
            if tracker is not None:  # after the step-time estimate, so logging never shifts the stop decision
                trk["steps"] += 1
                trk["syn"] += int(synthetic)
                if (step % log_every_steps == 0) if replay else (clock.elapsed() - trk["t"] >= log_every_s):
                    trk_row("train")
            if replay:
                due = step - last_val_step >= val_every_steps
            elif val_every_s:
                due = clock.elapsed() - last_val_t >= val_every_s
            else:
                by_epoch = val_windows is not None and st["windows_seen"] - last_val_w >= val_windows
                due = by_epoch or clock.elapsed() - last_val_t >= budget / 20
            if due:
                # without an epoch cap the time cadence is the only one, and it counts
                do_val(counts=replay or bool(val_every_s) or val_windows is None or by_epoch)
                if since_best >= int(cfg["patience"]):
                    stop = "early_stop"; break
        else:
            st["epochs"] += 1
            if step == step_at_epoch:
                stop = "no_training_targets"
                break
            # time-based cadence (replay, val_every_s): also validate at each epoch end; the default cadence
            # (windows and time) does not, so short epochs never add validations that count towards patience
            if (replay or (val_every_s and clock.elapsed() + val_est <= budget)) and last_val_step != step:
                do_val()
                if since_best >= int(cfg["patience"]):
                    stop = "early_stop"
    if last_val_step != step or best_state is None:
        do_val()  # final validation (soft stop leaves room for it)
    if best_state is None:
        raise StudentError("validation never produced a finite WQL")
    if custom_step and step > 0 and opt_steps[0] == 0 and hasattr(opt, "register_step_post_hook"):
        raise StudentError("train_step never called optimizer.step()")
    used = clock.elapsed()
    st.update(stop_reason=stop, budget_s=budget, max_epochs=epochs_cap, max_epochs_task=rule_cap,
              epochs_seen=round(st["windows_seen"] / max(len(train_ws), 1), 3), budget_used_s=round(used, 3), train_s=round(used, 3),
              steps=step, device=str(dev), torch_version=torch.__version__, tsarena_version=__version__,
              seed=seed, view=view, cfg=cfg_student, grad_accum=accum, ema=ema,
              custom_train_step=custom_step, **nparams)
    if dev.type == "cuda":
        st["peak_mem_mb"] = round(torch.cuda.max_memory_allocated(dev) / 2**20, 1)
    (ckpt_dir / "train_stats.json").write_text(json.dumps(st, indent=2))
    if not replay and used > budget * HARD_FACTOR + 1.0:
        raise BudgetExceeded(f"fit used {used:.1f} s of a {budget:.1f} s budget")
    return st


# ------------------------------------------------------------------ predict


def _task_id(task_dir: Path) -> str:
    h = task_dir / "handle.json"
    if h.exists():
        return json.loads(h.read_text()).get("task_id", task_dir.name)
    return task_dir.name


def _load_test(task_dir: Path):
    spec = store.read_spec(task_dir)
    stats = store.read_stats(task_dir)
    ctx = store.read_split(task_dir, "test_ctx")
    if spec.regime == "regular":
        ws = RegularWindows.from_split(ctx, int(spec.context_length), int(spec.horizon), stats)
    else:
        ws = IrregularWindows(ctx, stats)
    return spec, ctx, ws


def _load_model(task_dir, code_dir, ckpt_dir, spec: TaskSpec, dev):
    ck = torch.load(Path(ckpt_dir) / "best.pt", map_location="cpu", weights_only=True)
    sub = load_submission(code_dir)
    cfg_student = ck["cfg"]
    cfg = {**LOOP_DEFAULTS, **cfg_student}
    model = student_call("build_model", sub.build_model, copy.deepcopy(cfg_student), spec)
    student_call("load_state_dict", model.load_state_dict, ck["state_dict"])
    return model.to(dev).eval(), cfg


def _sync(dev) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _predict_batch(model, ws, idx, view, spec, dev, use_amp, Q, timing: list | None = None) -> list[np.ndarray]:
    """Forward one batch of windows idx; returns one host array per window (copied at once):
    regular [H, C, Q], irregular [n_queries, Q]. Appends the pure forward time (s) to `timing`."""
    batch = make_batch(ws, idx, view, with_target=False)
    b = batch.to(dev)
    _sync(dev)
    t = time.perf_counter()
    if use_amp:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = student_call("forward", model, b)
    else:
        out = student_call("forward", model, b)
    _sync(dev)
    if timing is not None:
        timing.append(time.perf_counter() - t)
    if not torch.is_tensor(out):
        raise StudentError("forward must return a Tensor")
    o = out.detach().float().cpu().numpy().copy()  # copy at once
    B = len(idx)
    if spec.regime == "regular":
        H, C = ws.H, ws.C
        if view == "obs":
            if o.shape != (B, H * C, Q):
                raise StudentError(f"forward returned {o.shape}, expected {(B, H * C, Q)}")
            o = o.reshape(B, H, C, Q)
        elif o.shape != (B, H, C, Q):
            raise StudentError(f"forward returned {o.shape}, expected {(B, H, C, Q)}")
        return list(o)
    nq = ws.n_queries(idx)
    if o.shape[:2] != tuple(b.q_mask.shape) or o.shape[2] != Q:
        raise StudentError(f"forward returned {o.shape}, expected {(*b.q_mask.shape, Q)}")
    return [o[r, :n] for r, n in enumerate(nq)]


def predict(task_dir, code_dir, ckpt_dir, out_dir, seed: int, device: str = "cpu",
            budget_s: float | None = None, task_id: str | None = None) -> Path:
    """Rebuild the model from best.pt (cfg + TaskSpec), predict test windows in time order, and write
    pred/<task_id>/seed<seed>.npz in z-units with the window hash of test_ctx. Timing and counts go to
    <out_dir>/predict_info_seed<seed>.json (see `predict_with_info`)."""
    return predict_with_info(task_dir, code_dir, ckpt_dir, out_dir, seed, device, budget_s, task_id)[0]


def predict_with_info(task_dir, code_dir, ckpt_dir, out_dir, seed: int, device: str = "cpu",
                      budget_s: float | None = None, task_id: str | None = None) -> tuple[Path, dict]:
    """`predict`, also returning the info dict. `ms_per_window` is the median over batches of the pure
    forward time per window (torch.no_grad, after one warm-up batch, CUDA-synchronized; excludes
    collation, host copies and model loading)."""
    task_dir = Path(task_dir)
    spec, ctx, ws = _load_test(task_dir)
    whash = store.window_hash(ctx)
    budget = float(budget_s if budget_s is not None else spec.predict_budget_s)
    Q = len(spec.quantile_levels)
    dev = torch.device(device)
    set_seed(seed)
    clock = _Clock()
    model, cfg = _load_model(task_dir, code_dir, ckpt_dir, spec, dev)
    view = cfg["view"]
    use_amp = bool(cfg["amp"]) and native_bf16(dev)
    bs = int(cfg["val_batch_size"])
    outs, per_window = [], []
    with torch.no_grad():
        for k, i in enumerate(range(0, len(ws), bs)):  # time order
            idx = np.arange(i, min(i + bs, len(ws)))
            tm: list = []
            outs.extend(_predict_batch(model, ws, idx, view, spec, dev, use_amp, Q, tm))
            if k > 0 or len(ws) <= bs:  # first batch is the warm-up (kept only if it is the only one)
                per_window.append(tm[0] / len(idx))
            if clock.elapsed() > budget * HARD_FACTOR + 1.0:
                raise BudgetExceeded(f"predict exceeded its {budget:.1f} s budget")
    if spec.regime == "regular":
        q = np.stack(outs, 0) if outs else np.zeros((0, ws.H, ws.C, Q), np.float32)
    else:
        q = np.concatenate(outs, 0) if outs else np.zeros((0, Q), np.float32)
    if not np.all(np.isfinite(q)):
        raise StudentError("predictions contain NaN or inf")
    if spec.regime == "irregular" and len(q) != int(ws.q_off[-1]):
        raise StudentError("prediction count does not match the number of queries")
    path = store.write_pred(out_dir, task_id or _task_id(task_dir), seed, q, whash)
    info = {"n_windows": len(ws), "batch_size": bs, "device": str(dev), "amp": use_amp,
            "ms_per_window": round(1000 * float(np.median(per_window)), 4) if per_window else None,
            "forward_batches_timed": len(per_window), "predict_s": round(clock.elapsed(), 3),
            "pred": str(path)}
    (Path(out_dir) / f"predict_info_seed{seed}.json").write_text(json.dumps(info, indent=2))
    return path, info


# ------------------------------------------------------------------ statelessness re-check

RECHECK_FRAC, RECHECK_MIN = 0.02, 4
RECHECK_RTOL, RECHECK_ATOL = 1e-4, 1e-4  # z-units; AMP (bf16) runs use RECHECK_TOL_AMP for both
RECHECK_TOL_AMP = 5e-2  # bf16 rounding steps (1/64 to 1/8 at |z| up to 32) between batch compositions


def recheck_indices(n_windows: int, frac: float = RECHECK_FRAC, seed: int = 0, minimum: int = RECHECK_MIN) -> np.ndarray:
    """A random subset of window indices (max(minimum, ceil(frac n)), at most n), in shuffled order."""
    k = min(int(n_windows), max(int(minimum), math.ceil(float(frac) * int(n_windows))))
    return np.random.default_rng([int(seed), 7]).permutation(int(n_windows))[:k]


def recheck(task_dir, code_dir, ckpt_dir, out_dir, seed: int, device: str = "cpu", frac: float = RECHECK_FRAC,
            idx_seed: int = 0, budget_s: float | None = None) -> Path:
    """Re-predict a random subset of test windows with a model rebuilt from best.pt, each inside the batch it
    had in `predict` (consecutive chunks of val_batch_size), the batches in shuffled order. Must run in a
    fresh process (the caller's job). The first of these batches runs twice and its first output is discarded,
    so every checked batch follows a different call than in `predict`: state kept across calls (or draws
    from the global random state) changes its output, even when the task has a single batch. Same batch
    shapes give the same GPU kernels, so an honest model matches its first predictions closely. Writes
    <out_dir>/recheck/seed<seed>.npz: idx [k] int64, off [k+1] int64, flat [sum, Q] float32 (rows of a
    regular window are its H*C targets in (h, c) order; of an irregular window, its queries)."""
    task_dir = Path(task_dir)
    spec, _, ws = _load_test(task_dir)
    budget = float(budget_s if budget_s is not None else spec.predict_budget_s)
    Q = len(spec.quantile_levels)
    dev = torch.device(device)
    set_seed(seed)
    clock = _Clock()
    model, cfg = _load_model(task_dir, code_dir, ckpt_dir, spec, dev)
    use_amp = bool(cfg["amp"]) and native_bf16(dev)
    idx = recheck_indices(len(ws), frac, idx_seed)
    bs = max(1, int(cfg["val_batch_size"]))
    batches = sorted({int(i) // bs for i in idx})
    order = np.random.default_rng([int(idx_seed), 3]).permutation(len(batches))
    got: dict[int, np.ndarray] = {}
    with torch.no_grad():
        for n, j in enumerate([order[0], *order] if len(order) else []):
            b = batches[j]
            bidx = np.arange(b * bs, min((b + 1) * bs, len(ws)))
            outs = _predict_batch(model, ws, bidx, cfg["view"], spec, dev, use_amp, Q)
            if n == 0:
                continue  # the warm-up call: its output is not compared
            for i in idx:
                if int(i) // bs == b:
                    got[int(i)] = outs[int(i) - b * bs].reshape(-1, Q)
            if clock.elapsed() > budget * HARD_FACTOR + 1.0:
                raise BudgetExceeded(f"recheck exceeded its {budget:.1f} s budget")
    rows = [got[int(i)] for i in idx]
    off = np.concatenate([[0], np.cumsum([len(r) for r in rows])]).astype(np.int64)
    p = Path(out_dir) / "recheck" / f"seed{seed}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, idx=idx.astype(np.int64), off=off,
             flat=np.concatenate(rows, 0).astype(np.float32) if rows else np.zeros((0, Q), np.float32),
             amp=np.array(use_amp))
    return p


def recheck_compare(task_dir, pred_path, recheck_path, rtol: float | None = None, atol: float | None = None) -> dict:
    """Host side: compare re-predicted windows with the first predictions. Both files are read with
    allow_pickle=False. Returns dict(ok, n_windows, n_bad, max_abs, tol)."""
    pred = store.read_pred(pred_path)["quantiles"]
    with np.load(recheck_path, allow_pickle=False) as z:
        idx, off, flat = z["idx"], z["off"], z["flat"]
        amp = bool(z["amp"]) if "amp" in z.files else False
    if rtol is None:
        rtol = RECHECK_TOL_AMP if amp else RECHECK_RTOL
    if atol is None:
        atol = RECHECK_TOL_AMP if amp else RECHECK_ATOL
    Q = pred.shape[-1]
    if pred.ndim == 4:  # regular [N, H, C, Q]
        first = [pred[i].reshape(-1, Q) for i in idx]
    else:
        q_off = store.read_split(task_dir, "test_ctx")["q_off"]
        first = [pred[q_off[i]:q_off[i + 1]] for i in idx]
    n_bad, max_abs = 0, 0.0
    if len(off) != len(idx) + 1 or int(off[-1]) != len(flat):
        return {"ok": False, "n_windows": len(idx), "n_bad": len(idx), "max_abs": float("inf"),
                "tol": [rtol, atol], "error": "malformed recheck file"}
    for j, a in enumerate(first):
        b = flat[off[j]:off[j + 1]]
        if a.shape != b.shape or not np.all(np.isfinite(b)):
            n_bad += 1
            max_abs = float("inf")
            continue
        d = np.abs(a.astype(np.float64) - b)
        max_abs = max(max_abs, float(d.max()) if d.size else 0.0)
        if np.any(d > atol + rtol * np.abs(a)):
            n_bad += 1
    return {"ok": n_bad == 0, "n_windows": len(idx), "n_bad": int(n_bad), "max_abs": max_abs,
            "tol": [rtol, atol]}
