"""Two-cap fit budget: an epoch cap (windows seen) and a wall-time cap; whichever comes first stops training."""

from __future__ import annotations

import json

import pytest
from test_hooks_loop import make_sub

from tsarena import loop, store
from tsarena.api import TaskSpec

PROGRESS = '''
def augment(batch, rng, progress):
    with open(LOG, "a") as f:
        f.write(f"{progress}\\n")
    return batch
'''


@pytest.fixture(scope="module")
def tasks(tmp_path_factory):
    root = tmp_path_factory.mktemp("tasks_ep")
    return {"regular": store.make_synthetic_task(root, "ep_reg", "regular", missing=0.1),
            "irregular": store.make_synthetic_task(root, "ep_irr", "irregular", n_windows=400)}


def n_train(td) -> int:
    spec = store.read_spec(td)
    return len(loop.load_windows(td, "train", spec, store.read_stats(td)))


@pytest.mark.parametrize("regime", ["regular", "irregular"])
def test_epoch_cap_stops_training(tasks, tmp_path, regime):
    td = tasks[regime]
    code = make_sub(tmp_path, '"patience": 1000')
    st = loop.fit(td, code, tmp_path / "ck", seed=0, budget_s=600, max_epochs=8)
    assert st["stop_reason"] == "epochs"
    n = n_train(td)
    assert 8 * n <= st["windows_seen"] < 8 * n + 8  # the cap is checked before each step (batch size 8)
    assert st["epochs_seen"] == pytest.approx(st["windows_seen"] / n, abs=1e-3)
    assert st["max_epochs"] == 8
    assert st["steps"] >= 60
    assert 8 <= st["n_val"] <= 10  # once per epoch, plus the final validation


def test_spec_max_epochs_is_the_default(tasks, tmp_path):
    td = tmp_path / "t"
    store.make_synthetic_task(tmp_path, "t", "irregular")
    spec = json.loads((td / "spec.json").read_text())
    spec["max_epochs"] = 1
    (td / "spec.json").write_text(json.dumps(spec))
    st = loop.fit(td, make_sub(tmp_path, '"patience": 1000'), tmp_path / "ck", seed=0, budget_s=600)
    assert st["stop_reason"] == "epochs" and st["max_epochs"] == 1


def test_progress_follows_the_epoch_fraction(tasks, tmp_path):
    log = tmp_path / "progress.txt"
    code = make_sub(tmp_path, '"patience": 1000', PROGRESS.replace("LOG", repr(str(log))))
    loop.fit(tasks["irregular"], code, tmp_path / "ck", seed=0, budget_s=600, max_epochs=3)
    calls = [float(x) for x in log.read_text().split()]
    assert calls == sorted(calls) and calls[-1] > 0.95 and calls[0] < 0.05


def test_time_cap_still_binds(tasks, tmp_path):
    st = loop.fit(tasks["regular"], make_sub(tmp_path, '"patience": 1000'), tmp_path / "ck", seed=0,
                  budget_s=2, max_epochs=10_000)
    assert st["stop_reason"] == "budget"


def test_old_spec_has_no_epoch_cap():
    d = TaskSpec(regime="irregular", n_channels=2, context_length=1.0, horizon=1.0).to_dict()
    d.pop("max_epochs")
    assert TaskSpec.from_dict(d).max_epochs is None


def test_validation_once_per_epoch(tasks, tmp_path):
    st = loop.fit(tasks["irregular"], make_sub(tmp_path, '"patience": 1000'), tmp_path / "ck", seed=0,
                  budget_s=600, max_epochs=30)
    assert 29 <= st["n_val"] <= 32  # one per epoch, plus the final validation


def test_patience_counts_epochs(tasks, tmp_path):
    """lr 0 never improves after the first validation: patience 3 stops after about 4 epochs of 40."""
    st = loop.fit(tasks["irregular"], make_sub(tmp_path, '"patience": 3, "lr": 0.0'), tmp_path / "ck", seed=0,
                  budget_s=600, max_epochs=40)
    assert st["stop_reason"] == "early_stop"
    assert 3 <= st["epochs_seen"] <= 5


def test_config_max_epochs_only_lowers_the_cap(tasks, tmp_path):
    td = tasks["irregular"]
    st = loop.fit(td, make_sub(tmp_path, '"patience": 1000, "max_epochs": 3'), tmp_path / "a", seed=0,
                  budget_s=600, max_epochs=8)
    assert st["stop_reason"] == "epochs" and st["max_epochs"] == 3 and st["max_epochs_task"] == 8
    assert 3 <= st["epochs_seen"] < 3.2
    st = loop.fit(td, make_sub(tmp_path, '"patience": 1000, "max_epochs": 50'), tmp_path / "b", seed=0,
                  budget_s=600, max_epochs=4)
    assert st["max_epochs"] == 4 and 4 <= st["epochs_seen"] < 4.2


def test_val_per_epoch(tasks, tmp_path):
    st = loop.fit(tasks["irregular"], make_sub(tmp_path, '"patience": 1000, "val_per_epoch": 4'), tmp_path / "ck",
                  seed=0, budget_s=600, max_epochs=5)
    assert 19 <= st["n_val"] <= 22


@pytest.mark.parametrize("bad", ['"max_epochs": 0', '"max_epochs": "3"', '"val_per_epoch": 0', '"val_per_epoch": 1.5'])
def test_bad_epoch_switches(tasks, tmp_path, bad):
    from tsarena.submission import StudentError
    with pytest.raises(StudentError):
        loop.fit(tasks["irregular"], make_sub(tmp_path, bad), tmp_path / "ck", seed=0, budget_s=60, max_epochs=2)


def test_patience_counts_epochs_on_slow_hardware(tasks, tmp_path, monkeypatch):
    """Slow steps make the time fallback validate several times per epoch; those validations keep the
    best checkpoint but never count toward patience, so early stopping still happens after N epochs."""
    class SlowClock:
        def __init__(self):
            self.t = 0.0

        def elapsed(self):
            self.t += 5.0  # every reading: 5 s later
            return self.t

    monkeypatch.setattr(loop, "_Clock", SlowClock)
    st = loop.fit(tasks["irregular"], make_sub(tmp_path, '"patience": 3, "lr": 0.0'), tmp_path / "ck", seed=0,
                  budget_s=6000, max_epochs=40)
    assert st["stop_reason"] == "early_stop"
    assert st["n_val"] > st["epochs_seen"] + 3  # the time fallback did validate within epochs
    assert 3 <= st["epochs_seen"] <= 5
