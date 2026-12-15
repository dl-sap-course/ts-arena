"""Runtime guards in the loop: pure-forward ms_per_window, and the 2% statelessness re-check."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from tsarena import loop, run, store

STARTERS = Path(__file__).resolve().parents[1] / "starters"

SLOW = '''

class _Slow(torch.nn.Module):
    """Constant forecast plus a large matmul chain per call: a deliberately slow forward."""
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.register_buffer("w", torch.randn(768, 768) / 768 ** 0.5)

    def forward(self, b):
        x = self.w
        for _ in range(40):
            x = torch.tanh(x @ self.w)
        return self.inner(b) + 0.0 * x.mean()


def build_model(cfg, task):  # noqa: F811
    return _Slow(Constant(task.n_channels))
'''

STATEFUL = '''

class _Stateful(torch.nn.Module):
    """Leaks across forward calls: adds a running mean of earlier contexts to the output."""
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.prev = 0.0

    def forward(self, b):
        out = self.inner(b) + 0.5 * self.prev
        self.prev = float(b.ctx_v.mean())
        return out


def build_model(cfg, task):  # noqa: F811
    return _Stateful(Constant(task.n_channels))
'''


def _variant(tmp_path: Path, name: str, extra: str) -> Path:
    d = tmp_path / name
    shutil.copytree(STARTERS / "constant", d, ignore=shutil.ignore_patterns("__pycache__"))
    m = d / "submission" / "model.py"
    m.write_text(m.read_text() + extra)
    return d


@pytest.fixture(scope="module")
def tasks(tmp_path_factory):
    root = tmp_path_factory.mktemp("tasks")
    return {"regular": store.make_synthetic_task(root, "rt_reg", "regular", n_windows=256),
            "irregular": store.make_synthetic_task(root, "rt_irr", "irregular", n_windows=256)}


def _fit(td, code, ck):
    loop.fit(td, code, ck, seed=0, budget_s=30, max_steps=3)


def test_ms_per_window_measures_the_forward(tasks, tmp_path):
    td = tasks["regular"]
    slow = _variant(tmp_path, "slow", SLOW)
    res = {}
    for name, code in (("constant", STARTERS / "constant"), ("slow", slow)):
        _fit(td, code, tmp_path / f"ck_{name}")
        _, info = loop.predict_with_info(td, code, tmp_path / f"ck_{name}", tmp_path / f"o_{name}", seed=0)
        res[name] = info["ms_per_window"]
        assert info["forward_batches_timed"] >= 1
        on_disk = json.loads((tmp_path / f"o_{name}" / "predict_info_seed0.json").read_text())
        assert on_disk["ms_per_window"] == info["ms_per_window"]
    assert res["constant"] > 0
    assert res["slow"] > 5 * res["constant"], res


@pytest.mark.parametrize("regime", ["regular", "irregular"])
@pytest.mark.parametrize("name", ["constant", "dlinear", "patchtst", "mtan"])
def test_starters_pass_recheck(tasks, tmp_path, name, regime):
    td = tasks[regime]
    _fit(td, STARTERS / name, tmp_path / "ck")
    pred = loop.predict(td, STARTERS / name, tmp_path / "ck", tmp_path / "out", seed=0)
    rp = loop.recheck(td, STARTERS / name, tmp_path / "ck", tmp_path / "re", seed=0, idx_seed=5)
    cmp = loop.recheck_compare(td, pred, rp)
    assert cmp["ok"], cmp
    n = len(loop._load_test(td)[2])
    assert cmp["n_windows"] == min(n, max(4, int(np.ceil(0.02 * n))))


@pytest.mark.parametrize("regime", ["regular", "irregular"])
def test_stateful_submission_is_flagged(tasks, tmp_path, regime):
    td = tasks[regime]
    code = _variant(tmp_path, "stateful", STATEFUL)
    _fit(td, code, tmp_path / "ck")
    pred = loop.predict(td, code, tmp_path / "ck", tmp_path / "out", seed=0)
    rp = loop.recheck(td, code, tmp_path / "ck", tmp_path / "re", seed=0, idx_seed=1)
    cmp = loop.recheck_compare(td, pred, rp)
    assert not cmp["ok"] and cmp["n_bad"] > 0


def test_recheck_indices():
    a = loop.recheck_indices(1000, 0.02, seed=3)
    assert len(a) == 20 and len(set(a.tolist())) == 20
    assert len(loop.recheck_indices(10, 0.02)) == 4
    assert len(loop.recheck_indices(3, 0.02)) == 3
    assert not np.array_equal(a, np.sort(a))  # shuffled order


def test_run_predict_recheck_fresh_process(tasks, tmp_path, capsys):
    """`tsarena.run predict --recheck-frac` re-predicts in a new process: starter ok, stateful exit 2."""
    td = tasks["regular"]
    common = ["--data", str(td), "--seed", "0", "--budget", "60"]
    ok = STARTERS / "constant"
    _fit(td, ok, tmp_path / "ck_ok")
    assert run.main(["predict", "--code", str(ok), "--ckpt", str(tmp_path / "ck_ok"), "--out",
                     str(tmp_path / "o_ok"), "--recheck-frac", "0.02", *common]) == run.EXIT_OK
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["recheck_ok"] and out["ms_per_window"] > 0
    bad = _variant(tmp_path, "stateful", STATEFUL)
    _fit(td, bad, tmp_path / "ck_bad")
    rc = run.main(["predict", "--code", str(bad), "--ckpt", str(tmp_path / "ck_bad"), "--out",
                   str(tmp_path / "o_bad"), "--recheck-frac", "0.02", *common])
    assert rc == run.EXIT_STUDENT
    assert "stateful" in capsys.readouterr().err


def test_validation_forward_error_is_a_student_error():
    """An exception in the student's forward during validation is the team's error, not an infra fault."""
    import numpy as np
    import pytest
    import torch

    from tsarena import loop
    from tsarena.submission import StudentError

    class Boom(torch.nn.Module):
        def forward(self, batch):
            raise RuntimeError("CUBLAS_STATUS_NOT_SUPPORTED")

    called = {}

    class FakeBatch:
        def to(self, device):
            return self

    def fake_make_batch(ws, idx, view):
        called["n"] = len(idx)
        return FakeBatch()

    orig = loop.make_batch
    loop.make_batch = fake_make_batch
    try:
        with pytest.raises(StudentError, match="forward \\(validation\\) failed"):
            loop.evaluate(Boom(), [0, 1], np.arange(2), "grid", {"val_batch_size": 2}, torch.device("cpu"), False,
                          [0.5])
    finally:
        loop.make_batch = orig
    assert called["n"] == 2


BATCH_ROUNDING = '''

class _BatchShape(torch.nn.Module):
    """No state across calls, but the output depends slightly on the batch shape, as GPU kernels do."""
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, b):
        out = self.inner(b)
        return out + 1e-3 * out.shape[0]


def build_model(cfg, task):  # noqa: F811
    return _BatchShape(Constant(task.n_channels))
'''


@pytest.mark.parametrize("regime", ["regular", "irregular"])
def test_recheck_uses_the_original_batches(tasks, tmp_path, regime):
    """Windows are re-predicted inside their own batch (several batches, the last one partial): rounding that
    depends on the batch shape passes, which a one-window-per-call recheck would flag."""
    td = tasks[regime]
    code = _variant(tmp_path, "batchshape", BATCH_ROUNDING)
    loop.fit(td, code, tmp_path / "ck", seed=0, max_steps=3, cfg_overrides={"val_batch_size": 5})
    pred = loop.predict(td, code, tmp_path / "ck", tmp_path / "out", seed=0)
    rp = loop.recheck(td, code, tmp_path / "ck", tmp_path / "re", seed=0, frac=0.5, idx_seed=2)
    cmp = loop.recheck_compare(td, pred, rp)
    assert cmp["ok"] and cmp["n_windows"] > 5, cmp
