"""Collation, binning helpers and submission loading."""

import json

import numpy as np
import pytest
import torch

from tsarena import loop, store, views
from tsarena.submission import StudentError, checked_config, load_submission


def test_regular_grid_and_obs_agree(tmp_path):
    td = store.make_synthetic_task(tmp_path, "r", "regular", missing=0.2)
    spec, stats = store.read_spec(td), store.read_stats(td)
    ws = loop.load_windows(td, "train", spec, stats)
    idx = np.arange(5)
    g, o = ws.grid(idx), ws.obs(idx)
    B, L, C = g.x.shape
    assert torch.equal(g.x.reshape(B, -1), o.ctx_v) and torch.equal(g.mask.reshape(B, -1), o.ctx_mask)
    assert torch.equal(g.target.reshape(B, -1), o.target) and torch.equal(g.target_mask.reshape(B, -1), o.q_mask)
    assert not torch.isnan(g.x).any() and (g.x[~g.mask] == 0).all()
    raw = store.read_split(td, "train")["values"]
    s = int(store.read_split(td, "train")["starts"][2])
    z = (raw[s:s + L] - stats["mean"]) / stats["std"]
    np.testing.assert_allclose(np.nan_to_num(z), g.x[2].numpy(), rtol=1e-5, atol=1e-5)
    # binning a regular window with one bin per step recovers the grid exactly
    x, m = views.obs_to_grid(o, C, L, -L, 0.0)
    assert torch.equal(m, g.mask) and torch.allclose(x, g.x)


def test_binning_keeps_every_observation(tmp_path):
    td = store.make_synthetic_task(tmp_path, "i", "irregular")
    spec, stats = store.read_spec(td), store.read_stats(td)
    ws = loop.load_windows(td, "train", spec, stats)
    b = ws.obs(np.arange(8))
    x, m = views.obs_to_grid(b, spec.n_channels, 16, -spec.context_length, 0.0)
    assert m.sum() <= b.ctx_mask.sum()
    # sum over bins of (mean * count) equals the sum of observed values
    cnt = torch.zeros(8, 16 * spec.n_channels)
    k = views._bin_index(b.ctx_t, -spec.context_length, 0.0, 16) * spec.n_channels + b.ctx_c
    cnt.scatter_add_(1, k, b.ctx_mask.float())
    assert torch.allclose((x.reshape(8, -1) * cnt).sum(1), (b.ctx_v * b.ctx_mask).sum(1), atol=1e-4)
    grid = torch.randn(8, 4, spec.n_channels, 9)
    q = views.grid_to_queries(grid, b, 0.0, spec.horizon)
    assert q.shape == (*b.q_mask.shape, 9)
    kq = views._bin_index(b.q_t, 0.0, spec.horizon, 4)
    assert torch.equal(q[0, 0], grid[0, kq[0, 0], b.q_c[0, 0]])


def test_sort_and_pinball():
    p = torch.tensor([[3.0, 1.0, 2.0]])
    assert torch.equal(views.sort_quantiles(p), torch.tensor([[1.0, 2.0, 3.0]]))
    y = torch.zeros(4)
    pred = torch.zeros(4, 9)
    assert float(views.pinball(pred, y, torch.ones(4, dtype=torch.bool), np.linspace(0.1, 0.9, 9))) == 0.0


def _write(tmp_path, body):
    d = tmp_path / "code" / "submission"
    d.mkdir(parents=True)
    (d / "model.py").write_text(body)
    return tmp_path / "code"


def test_bad_submissions(tmp_path):
    spec = store.read_spec(store.make_synthetic_task(tmp_path, "i", "irregular"))
    with pytest.raises(StudentError, match="build_model"):
        load_submission(_write(tmp_path / "a", "def config(task):\n    return {'view': 'obs'}\n"))
    sub = load_submission(_write(tmp_path / "b", "def build_model(c, t):\n    pass\ndef config(task):\n    return {'view': 'grid'}\n"))
    with pytest.raises(StudentError, match="view"):
        checked_config(sub, spec)
    sub = load_submission(_write(tmp_path / "c", "import random\ndef build_model(c, t):\n    pass\n"
                                 "def config(task):\n    return {'view': 'obs', 'r': random.random()}\n"))
    with pytest.raises(StudentError, match="pure"):
        checked_config(sub, spec)


def test_wrong_shape_is_student_error(tmp_path):
    td = store.make_synthetic_task(tmp_path, "i", "irregular")
    code = _write(tmp_path, "import torch\ndef config(task):\n    return {'view': 'obs'}\n"
                  "class M(torch.nn.Module):\n    def __init__(self):\n        super().__init__(); self.w = torch.nn.Linear(1, 1)\n"
                  "    def forward(self, b):\n        return self.w(b.q_t.unsqueeze(-1))\n"
                  "def build_model(c, t):\n    return M()\n")
    with pytest.raises(StudentError, match="shape"):
        loop.fit(td, code, tmp_path / "ck", seed=0, budget_s=2)


def test_run_entry_point_exit_codes(tmp_path):
    from pathlib import Path

    from tsarena import run
    td = store.make_synthetic_task(tmp_path, "r", "regular")
    starters = Path(__file__).resolve().parents[1] / "starters"
    rc = run.main(["smoke", "--code", str(starters / "dlinear"), "--data", str(td), "--ckpt", str(tmp_path / "ck"),
                   "--out", str(tmp_path / "out")])
    assert rc == 0 and (tmp_path / "out" / "pred" / "r" / "seed0.npz").exists()
    bad = _write(tmp_path / "bad", "def config(task):\n    return {'view': 'obs'}\ndef build_model(c, t):\n    raise ValueError('x')\n")
    assert run.main(["fit", "--code", str(bad), "--data", str(td), "--ckpt", str(tmp_path / "ck2")]) == 2
    slow = _write(tmp_path / "slow", "import torch\nfrom tsarena.views import pinball\n"
                  "def config(task):\n    return {'view': 'grid'}\n"
                  "class M(torch.nn.Module):\n    def __init__(self, H, C):\n        super().__init__(); self.w = torch.nn.Parameter(torch.zeros(9)); self.H, self.C = H, C\n"
                  "    def forward(self, b):\n        import time as _t; _t.sleep(0.5)\n"
                  "        return self.w.expand(b.x.shape[0], self.H, self.C, 9)\n"
                  "def build_model(c, t):\n    import time as _t; _t.sleep(2.0)\n    return M(int(t.horizon), t.n_channels)\n")
    assert run.main(["fit", "--code", str(slow), "--data", str(td), "--ckpt", str(tmp_path / "ck3"), "--budget", "0.5"]) == 3
    assert json.loads((tmp_path / "ck3" / "train_stats.json").read_text())["budget_used_s"] > 0.5
