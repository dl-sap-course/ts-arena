"""Experiment tracking for local runs: --set overrides, the curves and run index, compare, and the guarantees
that tracking never changes training and that overridden runs never count for a release."""

import csv
import json
import shutil
from pathlib import Path

import pytest
import yaml

from tsarena import cli, loop, store
from tsarena import results as R
from tsarena import track as TR

KIT = Path(__file__).resolve().parents[1]


@pytest.fixture
def team(tmp_path):
    dst = tmp_path / "team"
    shutil.copytree(KIT / "template", dst, ignore=shutil.ignore_patterns("__pycache__"))
    t = yaml.safe_load((dst / "team.yaml").read_text())
    t["team"], t["members"] = "test-team", ["m-a1b2"]
    (dst / "team.yaml").write_text(yaml.safe_dump(t))
    return dst


@pytest.fixture
def tasks(tmp_path):
    root = tmp_path / "tasks"
    store.make_synthetic_task(root, "ta", "regular", train_budget_s=2.0)
    store.make_synthetic_task(root, "tb", "irregular", train_budget_s=2.0)
    return root


def _run(team, tasks, work, *extra):
    return cli.main(["run", "--local", "--code", str(team), "--tasks", str(tasks), "--work", str(work),
                     "--max-steps", "12", "--who", "ana", *extra])


def test_parse_sets_and_backends(tmp_path):
    f = tmp_path / "exp.yaml"
    f.write_text("lr: 1e-3\nema: 0.999\nbatch_size: 64\n")
    assert TR.parse_sets(["lr=3e-4", "dropout=0.1", "amp=false", "grad_clip=1E1"], [str(f)]) == {
        "lr": 3e-4, "ema": 0.999, "dropout": 0.1, "amp": False, "batch_size": 64, "grad_clip": 10.0}
    assert TR.parse_sets(["dims=[64, 1e2]", "name=3e-4x"]) == {"dims": [64, 100.0], "name": "3e-4x"}
    with pytest.raises(ValueError):
        TR.parse_sets(["lr"])
    assert TR.parse_backends(None) == ["csv"]
    assert TR.parse_backends("csv,tensorboard") == ["csv", "tensorboard"]
    assert TR.parse_backends("none") == []
    with pytest.raises(ValueError):
        TR.parse_backends("mlflow")


def test_tracking_only_observes(team, tasks, tmp_path):
    """Same seed and steps with and without tracking: the same validation curve and the same checkpoint."""
    td = tasks / "ta"
    a = loop.fit(td, team, tmp_path / "a", 0, max_steps=12)
    tr = TR.Tracker(tmp_path / "w", "r", "ta", 0, ["csv"], {"who": "ana"})
    b = loop.fit(td, team, tmp_path / "b", 0, max_steps=12, tracker=tr)
    tr.finish({"val_wql": b["best_val_wql"]})
    assert [h[0] for h in a["val_history"]] == [h[0] for h in b["val_history"]]
    assert [h[2] for h in a["val_history"]] == [h[2] for h in b["val_history"]]
    rows = list(csv.DictReader((tmp_path / "w" / "runs" / "r" / "ta" / "seed0" / "metrics.csv").read_text().splitlines()))
    assert {r["phase"] for r in rows} == {"train", "val"}
    assert all(float(r["train_loss"]) > 0 for r in rows if r["phase"] == "train")
    assert [float(r["val_wql"]) for r in rows if r["phase"] == "val"] == pytest.approx(
        [h[2] for h in b["val_history"]], rel=1e-5)
    meta = json.loads((tmp_path / "w" / "runs" / "r" / "ta" / "seed0" / "meta.json").read_text())
    assert meta["who"] == "ana" and "cfg" in meta and meta["params"] > 0


def test_run_compare_and_release_rules(team, tasks, tmp_path, capsys):
    work = tmp_path / "work"
    assert _run(team, tasks, work, "--seeds", "0", "1", "2", "--name", "base", "--note", "template as is") == 0
    assert _run(team, tasks, work, "--seeds", "0", "--name", "lr-low", "--set", "lr=1e-4") == 0
    idx = TR.read_index([work])
    assert len(idx) == 8 and {r["run"] for r in idx} == {"base", "lr-low"}
    assert all(r["who"] == "ana" for r in idx)
    assert next(r for r in idx if r["run"] == "lr-low")["overrides"] == {"lr": 1e-4}
    for t in ("ta", "tb"):
        for s in (0, 1, 2):
            assert (work / "runs" / "base" / t / f"seed{s}" / "metrics.csv").is_file()
    # the override is applied and saved with the checkpoint
    ck = __import__("torch").load(work / "ckpt" / "ta" / "seed0" / "best.pt", weights_only=False)
    assert ck["cfg"]["lr"] == 1e-4
    # overridden cells are logged but never official
    led = [json.loads(x) for x in (work / R.LEDGER).read_text().splitlines()]
    assert [c["overrides"] for c in led if c["run"] == "lr-low"] == [{"lr": 1e-4}] * 2
    assert not any(R.official(c) for c in led if c["run"] == "lr-low")

    capsys.readouterr()
    assert cli.main(["compare", "--work", str(work), "--ref", "base"]) == 0
    out = capsys.readouterr().out
    assert "| base | ana |" in out and "±" in out and "(n=3)" in out and "ratio to base" in out
    assert "Fewer than 3 seeds in: lr-low" in out and "different budgets" not in out
    assert cli.main(["run", "--local", "--code", str(team), "--tasks", str(tasks), "--work", str(work),
                     "--max-steps", "6", "--name", "short"]) == 0
    capsys.readouterr()
    assert cli.main(["compare", "base", "short", "--work", str(work)]) == 0
    assert "different budgets, step caps or devices" in capsys.readouterr().out
    assert cli.main(["compare", "base", "--work", str(work), "--who", "nobody"]) == 0
    assert "no runs found" in capsys.readouterr().out


def test_log_none_writes_no_curves(team, tasks, tmp_path):
    work = tmp_path / "work"
    assert _run(team, tasks, work, "--log", "none") == 0
    assert not (work / "runs").exists()
    assert (work / R.LEDGER).is_file()


def test_bad_set_is_a_clean_error(team, tasks, tmp_path, capsys):
    assert _run(team, tasks, tmp_path / "w", "--set", "lr") == 2
    assert "key=value" in capsys.readouterr().err
    assert _run(team, tasks, tmp_path / "w", "--set", "view=nonsense") != 0  # StudentError: cell fails, run continues


def test_missing_backend_fails_before_training(team, tasks, tmp_path, capsys, monkeypatch):
    import builtins

    real = builtins.__import__

    def no_wandb(name, *a, **k):
        if name == "wandb":
            raise ImportError("no wandb")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_wandb)
    assert _run(team, tasks, tmp_path / "w", "--log", "csv,wandb") == 2
    assert "pip install wandb" in capsys.readouterr().err
    assert not (tmp_path / "w" / "ckpt").exists()
