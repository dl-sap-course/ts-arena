"""Optional hooks (augment, train_step) and loop switches (ema, grad_accum)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tsarena import loop, store
from tsarena.submission import StudentError, load_submission

GRID_MODEL = '''
import torch
from torch import nn

CALLS = {"augment": [], "forward": 0, "train_step": 0}

def config(task):
    if task.regime == "regular":
        return {"view": "grid", "lr": 1e-2, "batch_size": 8, "val_batch_size": 256, EXTRA}
    return {"view": "obs", "lr": 1e-2, "batch_size": 8, "val_batch_size": 256, EXTRA}

class M(nn.Module):
    def __init__(self, task):
        super().__init__()
        self.reg = task.regime == "regular"
        if self.reg:
            self.H = int(task.horizon)
            self.lin = nn.Linear(int(task.context_length), self.H * 9)
        self.p = nn.Parameter(torch.linspace(-1, 1, 9))
        self.w = nn.Parameter(torch.zeros(9))

    def forward(self, b):
        if self.training:
            CALLS["forward"] += 1
        if self.reg:
            B, L, C = b.x.shape
            return self.lin(b.x.transpose(1, 2)).view(B, C, self.H, 9).transpose(1, 2)
        return self.p.expand(*b.q_mask.shape, 9) + b.q_t.unsqueeze(-1) * self.w

def build_model(cfg, task):
    return M(task)
'''


def make_sub(tmp_path: Path, extra_cfg: str = "", hooks: str = "") -> Path:
    d = tmp_path / f"sub{len(list(tmp_path.iterdir()))}"
    (d / "submission").mkdir(parents=True)
    src = GRID_MODEL.replace("EXTRA", extra_cfg or '"_": 0') + "\n" + hooks
    (d / "submission" / "model.py").write_text(src)
    return d


@pytest.fixture(scope="module")
def tasks(tmp_path_factory):
    root = tmp_path_factory.mktemp("tasks")
    return {"regular": store.make_synthetic_task(root, "hk_reg", "regular", missing=0.1),
            "irregular": store.make_synthetic_task(root, "hk_irr", "irregular")}


def fit(td, code, ck, steps=8, **kw):
    return loop.fit(td, code, ck, seed=0, budget_s=60, max_steps=steps, **kw)


def state(ck: Path) -> dict:
    return torch.load(ck / "best.pt", weights_only=True)["state_dict"]


AUGMENT = '''
def augment(batch, rng, progress):
    CALLS["augment"].append((int(batch.target.shape[0]), float(progress)))
    noise = torch.as_tensor(rng.normal(0, 0.05, tuple(batch.ctx_v.shape)), dtype=batch.ctx_v.dtype)
    return type(batch)(ctx_t=batch.ctx_t, ctx_c=batch.ctx_c, ctx_v=batch.ctx_v + noise, ctx_mask=batch.ctx_mask,
                       q_t=batch.q_t, q_c=batch.q_c, q_mask=batch.q_mask, target=batch.target)
'''


def test_augment_only_train_batches(tasks, tmp_path):
    code = make_sub(tmp_path, hooks=AUGMENT)
    td = tasks["irregular"]
    st = fit(td, code, tmp_path / "ck", steps=6)
    import sys
    mod = [m for n, m in sys.modules.items() if n.startswith("_tsarena_submission_") and n.endswith(".model")
           and hasattr(m, "CALLS") and m.CALLS["augment"]][-1]
    calls = mod.CALLS["augment"]
    assert len(calls) == st["steps_real"] == 6
    assert all(b <= 8 for b, _ in calls)  # train batch size, never the val batch size (256)
    assert all(0 <= p <= 1 for _, p in calls)
    n = len(calls)
    loop.predict(td, code, tmp_path / "ck", tmp_path / "out", seed=0)
    assert len(mod.CALLS["augment"]) == n  # predict loads a fresh module; this one is untouched


def test_augment_bad_batch_rejected(tasks, tmp_path):
    bad = '''
def augment(batch, rng, progress):
    return type(batch)(ctx_t=batch.ctx_t, ctx_c=batch.ctx_c, ctx_v=batch.ctx_v, ctx_mask=batch.ctx_mask.float(),
                       q_t=batch.q_t, q_c=batch.q_c, q_mask=batch.q_mask, target=batch.target)
'''
    with pytest.raises(StudentError, match="masks bool"):
        fit(tasks["irregular"], make_sub(tmp_path, hooks=bad), tmp_path / "ck")
    wrong_type = "\ndef augment(batch, rng, progress):\n    return batch.ctx_v\n"
    with pytest.raises(StudentError, match="augment must return"):
        fit(tasks["irregular"], make_sub(tmp_path, hooks=wrong_type), tmp_path / "ck2")


def test_augment_deterministic(tasks, tmp_path):
    code = make_sub(tmp_path, hooks=AUGMENT)
    a = fit(tasks["irregular"], code, tmp_path / "a")
    b = fit(tasks["irregular"], code, tmp_path / "b")
    assert a["best_val_wql"] == b["best_val_wql"]


TRAIN_STEP = '''
def train_step(model, batch, optimizer, loss_fn, progress):
    CALLS["train_step"] += 1
    optimizer.zero_grad()
    loss = loss_fn(model(batch), batch)
    loss.backward()
    optimizer.step()
    return loss.item()
'''


def test_custom_train_step_used_and_counted(tasks, tmp_path):
    import sys
    code = make_sub(tmp_path, hooks=TRAIN_STEP)
    st = fit(tasks["regular"], code, tmp_path / "ck", steps=7)
    mod = [m for n, m in sys.modules.items() if n.startswith("_tsarena_submission_") and n.endswith(".model")
           and getattr(m, "CALLS", {}).get("train_step")][-1]
    assert mod.CALLS["train_step"] == st["steps"] == 7
    assert st["custom_train_step"] is True


def test_custom_train_step_must_step_optimizer(tasks, tmp_path):
    lazy = '''
def train_step(model, batch, optimizer, loss_fn, progress):
    return 0.0
'''
    with pytest.raises(StudentError, match="optimizer.step"):
        fit(tasks["regular"], make_sub(tmp_path, hooks=lazy), tmp_path / "ck")


def test_custom_train_step_refuses_accum(tasks, tmp_path):
    with pytest.raises(StudentError, match="default step only"):
        fit(tasks["regular"], make_sub(tmp_path, '"grad_accum": 2', TRAIN_STEP), tmp_path / "ck")


def test_ema_changes_evaluated_weights(tasks, tmp_path):
    td = tasks["regular"]
    a = fit(td, make_sub(tmp_path), tmp_path / "a", steps=10)
    b = fit(td, make_sub(tmp_path, '"ema": 0.9'), tmp_path / "b", steps=10)
    assert b["ema"] == 0.9 and np.isfinite(b["best_val_wql"])
    assert a["best_val_wql"] != b["best_val_wql"]
    sa, sb = state(tmp_path / "a"), state(tmp_path / "b")
    assert any(not torch.equal(sa[k], sb[k]) for k in sa)
    loop.predict(td, make_sub(tmp_path, '"ema": 0.9'), tmp_path / "b", tmp_path / "out", seed=0)


def test_grad_accum_counts_optimizer_steps(tasks, tmp_path):
    import sys
    code = make_sub(tmp_path, '"grad_accum": 3')
    st = fit(tasks["regular"], code, tmp_path / "ck", steps=4)
    mod = [m for n, m in sys.modules.items() if n.startswith("_tsarena_submission_") and n.endswith(".model")
           and getattr(m, "CALLS", {}).get("forward")][-1]
    assert st["steps"] == 4 and st["grad_accum"] == 3
    assert mod.CALLS["forward"] == 12  # 3 micro-batches per optimizer step


@pytest.mark.parametrize("bad", ['"grad_accum": 1.5', '"grad_accum": 0', '"ema": 1.0', '"ema": True'])
def test_bad_switch_values(tasks, tmp_path, bad):
    with pytest.raises(StudentError, match="config\\["):
        fit(tasks["regular"], make_sub(tmp_path, bad), tmp_path / "ck", steps=2)


def test_defaults_off():
    assert loop.LOOP_DEFAULTS["ema"] == 0 and loop.LOOP_DEFAULTS["grad_accum"] == 1
    json.dumps(loop.LOOP_DEFAULTS)


def test_hooks_loaded(tmp_path):
    sub = load_submission(make_sub(tmp_path, hooks=AUGMENT + TRAIN_STEP))
    assert callable(sub.augment) and callable(sub.train_step)
