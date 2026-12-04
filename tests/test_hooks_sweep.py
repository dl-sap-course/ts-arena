"""tsarena sweep: validation split only, grid and random trials, results table and best overrides."""

from __future__ import annotations

import builtins
import json
from pathlib import Path

import numpy as np
import pytest

from tsarena import cli, store, sweep

STARTERS = Path(__file__).resolve().parents[1] / "starters"


@pytest.fixture(scope="module")
def task_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("swtasks")
    store.make_synthetic_task(root, "sw_reg", "regular", missing=0.1)
    store.make_synthetic_task(root, "sw_irr", "irregular")
    return root


def test_trials_grid_and_random():
    space = {"lr": [1e-3, 1e-2], "ema": [0, 0.9]}
    assert len(sweep.trials(space, "grid")) == 4
    r = sweep.trials({"lr": {"log_uniform": [1e-4, 1e-2]}, "d": {"choice": [8, 16]}}, "random", 5, seed=1)
    assert len(r) == 5 and all(1e-4 <= t["lr"] <= 1e-2 and t["d"] in (8, 16) for t in r)
    assert r == sweep.trials({"lr": {"log_uniform": [1e-4, 1e-2]}, "d": {"choice": [8, 16]}}, "random", 5, seed=1)


def test_sweep_never_touches_test(task_root, tmp_path, monkeypatch, capsys):
    space = tmp_path / "space.yaml"
    space.write_text("mode: grid\nspace:\n  lr: [1e-3, 3.0e-3]\n  ema: [0, 0.9]\n")
    splits, opened = [], []
    real_read, real_open, real_np_load = store.read_split, builtins.open, np.load

    def read_split(task_dir, name):
        splits.append(name)
        return real_read(task_dir, name)

    def spy_open(file, *a, **k):
        opened.append(str(file))
        return real_open(file, *a, **k)

    def spy_np_load(file, *a, **k):
        opened.append(str(file))
        return real_np_load(file, *a, **k)

    monkeypatch.setattr(store, "read_split", read_split)
    monkeypatch.setattr(builtins, "open", spy_open)
    monkeypatch.setattr(np, "load", spy_np_load)
    out = tmp_path / "sw"
    rc = cli.main(["sweep", "--code", str(STARTERS / "dlinear"), "--tasks", str(task_root), "--space", str(space),
                   "--out", str(out), "--max-steps", "3"])
    assert rc == 0
    assert set(splits) == {"train", "val"}
    in_tasks = [Path(p) for p in opened if str(task_root) in p]
    assert in_tasks and not any("test" in p.name for p in in_tasks), [p.name for p in in_tasks]
    rows = (out / "results.csv").read_text().splitlines()
    assert len(rows) == 1 + 2 * 5  # header + 2 tasks x (baseline + 4 grid trials)
    best = json.loads((out / "best.json").read_text())
    assert set(best["per_task"]) == {"sw_reg", "sw_irr"}
    assert best["across_tasks"]["overrides"] in [{}] + sweep.trials({"lr": [1e-3, 3e-3], "ema": [0, 0.9]})
    assert "TaskSpec" in (out / "results.md").read_text()
    assert "config(task) must express" in capsys.readouterr().out
    assert not (out / "trials").exists()


def test_sweep_records_failed_trial(task_root, tmp_path):
    space = tmp_path / "s.yaml"
    space.write_text("grad_accum: [1, 0]\n")  # 0 is invalid: the trial fails, the sweep goes on
    best = sweep.run_sweep(STARTERS / "constant", [task_root / "sw_reg"], space, tmp_path / "o", max_steps=2,
                           log=lambda *_: None)
    txt = (tmp_path / "o" / "results.csv").read_text()
    assert "StudentError" in txt
    assert best["per_task"]["sw_reg"]["overrides"] != {"grad_accum": 0}
