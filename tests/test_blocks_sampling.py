"""Sampling helpers, and a flow-matching submission through fit, predict and the statelessness recheck."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tsarena import loop, store
from tsarena.api import QUANTILE_LEVELS
from tsarena.blocks import fixed_noise, samples_to_quantiles


def test_fixed_noise_repeatable_and_seeded():
    a, b = fixed_noise(4, 5, seed=3), fixed_noise(4, 5, seed=3)
    assert torch.equal(a, b) and a.shape == (4, 5) and a.dtype == torch.float32
    assert not torch.equal(a, fixed_noise(4, 5, seed=4))
    torch.manual_seed(0)
    x = torch.rand(3)
    torch.manual_seed(0)
    fixed_noise(10, seed=1)  # must not consume the global random state
    assert torch.equal(torch.rand(3), x)
    assert fixed_noise(2, 3, dtype=torch.float64).dtype == torch.float64


def test_samples_to_quantiles_matches_torch_quantile():
    s = torch.randn(200, 7, 3)
    got = samples_to_quantiles(s, dim=0)
    want = torch.quantile(s, torch.tensor(QUANTILE_LEVELS), dim=0).movedim(0, -1)
    assert got.shape == (7, 3, len(QUANTILE_LEVELS))
    assert torch.allclose(got, want, atol=1e-6)
    assert (got.diff(dim=-1) >= 0).all()
    one = samples_to_quantiles(torch.ones(1, 2), dim=0)
    assert torch.equal(one, torch.ones(2, len(QUANTILE_LEVELS)))
    other = samples_to_quantiles(s.movedim(0, -1), dim=-1)
    assert torch.allclose(other, got, atol=1e-6)


FLOW = '''
import torch
from torch import nn
from tsarena.blocks import fixed_noise, samples_to_quantiles

N_SAMPLES, N_STEPS = 32, 6


def config(task):
    return {"view": "obs", "lr": 1e-2, "batch_size": 8, "val_batch_size": 64}


class FlowModel(nn.Module):
    def __init__(self, task):
        super().__init__()
        self.emb = nn.Embedding(task.n_channels, 8)
        self.enc = nn.Linear(8 + 2, 16)
        self.v = nn.Sequential(nn.Linear(16 + 2, 32), nn.GELU(), nn.Linear(32, 1))
        self.register_buffer("noise", fixed_noise(N_SAMPLES, task.max_queries_per_window), persistent=False)

    def encode(self, b):
        m = b.ctx_mask.float()
        mean = (b.ctx_v * m).sum(1) / m.sum(1).clamp_min(1)
        f = torch.cat([self.emb(b.q_c), b.q_t[..., None], mean[:, None, None].expand(-1, b.q_t.shape[1], 1)], -1)
        return torch.tanh(self.enc(f))

    def velocity(self, h, x, t):
        t = torch.as_tensor(t, dtype=x.dtype, device=x.device).expand_as(x)
        return self.v(torch.cat([h.expand(*x.shape, h.shape[-1]), x[..., None], t[..., None]], -1))[..., 0]

    def forward(self, b):
        h = self.encode(b)
        B, M = b.q_t.shape
        x = NOISE_EXPR
        for k in range(N_STEPS):
            x = x + self.velocity(h[None], x, k / N_STEPS) / N_STEPS
        return samples_to_quantiles(x, dim=0)


def build_model(cfg, task):
    return FlowModel(task)


def train_step(model, batch, optimizer, loss_fn, progress):
    h = model.encode(batch)
    m = batch.q_mask.float()
    y = torch.where(batch.q_mask, batch.target, torch.zeros_like(batch.target))
    x0, t = torch.randn_like(y), torch.rand_like(y)
    err = (model.velocity(h, (1 - t) * x0 + t * y, t) - (y - x0)) ** 2
    loss = (err * m).sum() / m.sum().clamp_min(1)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.detach())
'''
SHARED = "self.noise[:, None, :M].expand(-1, B, -1)"  # one noise bank per query slot, shared by the batch
GLOBAL = "torch.randn(N_SAMPLES, B, M)"  # global random state: differs between predict and recheck


@pytest.fixture(scope="module")
def task(tmp_path_factory):
    return store.make_synthetic_task(tmp_path_factory.mktemp("flow"), "flow_irr", "irregular", n_windows=120)


def _sub(tmp_path, expr):
    d = tmp_path / "sub"
    (d / "submission").mkdir(parents=True)
    (d / "submission" / "model.py").write_text(FLOW.replace("NOISE_EXPR", expr))
    return d


@pytest.mark.parametrize(("expr", "stateless"), [(SHARED, True), (GLOBAL, False)])
def test_flow_head_and_the_recheck(task, tmp_path, expr, stateless):
    code = _sub(tmp_path, expr)
    st = loop.fit(task, code, tmp_path / "ck", seed=0, budget_s=60, max_steps=30)
    assert st["custom_train_step"] and np.isfinite(st["best_val_wql"])
    pred = loop.predict(task, code, tmp_path / "ck", tmp_path / "out", seed=0)
    q = store.read_pred(pred)["quantiles"]
    assert np.isfinite(q).all() and (np.diff(q, axis=-1) >= -1e-6).all()
    rp = loop.recheck(task, code, tmp_path / "ck", tmp_path / "re", seed=0, frac=0.2, idx_seed=1)
    assert loop.recheck_compare(task, pred, rp)["ok"] is stateless
