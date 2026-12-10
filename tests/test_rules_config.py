"""Rules: config/build_model/synthetic_batches may use TaskSpec fields only via arithmetic and thresholds."""

from __future__ import annotations

import shutil
import types
from pathlib import Path

import pytest

from tsarena.api import TaskSpec
from tsarena.validate import check_config_purity, check_param_cap, count_params, default_specs, validate_submission

TEMPLATE = Path(__file__).resolve().parents[1] / "template"

HEAD = "import math\nimport torch\n\ndef build_model(cfg, task):\n    return torch.nn.Linear(1, 9)\n\n"


def check(tmp_path, source: str):
    d = tmp_path / "repo"
    if not d.exists():
        shutil.copytree(TEMPLATE, d)
    (d / "submission" / "model.py").write_text(source)
    return validate_submission(d)


@pytest.mark.parametrize("body", [
    "    if task.n_channels > 100:\n        return {'view': 'obs', 'd': 32}\n    return {'view': 'obs', 'd': 64}",
    "    if task.n_channels == 1:\n        return {'view': 'obs'}\n    return {'view': 'obs', 'mix': True}",
    "    view = 'grid' if 'grid' in task.views else 'obs'\n    return {'view': view}",
    "    if task.regime == 'regular':\n        return {'view': 'grid'}\n    return {'view': 'obs'}",
    "    d = min(256, max(32, 8 * int(math.sqrt(task.n_channels))))\n    return {'view': 'obs', 'd': d}",
    "    p = max(1, int(task.context_length) // 16)\n    return {'view': 'obs', 'patches': p, 'h': task.horizon / 2}",
    "    cfg = {'view': 'obs'}\n    cfg.update({'lr': LR})\n    return cfg",
    "    return {'view': 'obs', 'd': width(task)}",
])
def test_allowed_configs(tmp_path, body):
    src = HEAD + "LR = 1e-3\n\ndef width(task):\n    return 64 if task.n_channels < 100 else 32\n\n" \
          "def config(task):\n" + body + "\n"
    rep = check(tmp_path, src)
    assert rep.ok, rep.format()


@pytest.mark.parametrize("body,needle", [
    ("    if task.n_channels == 7:\n        return {'view': 'grid'}\n    return {'view': 'obs'}", "n_channels"),
    ("    C = task.n_channels\n    if C == 21:\n        return {'view': 'grid'}\n    return {'view': 'obs'}", "n_channels"),
    ("    if task.context_length != 96.0:\n        return {'view': 'obs'}\n    return {'view': 'grid'}", "context_length"),
    ("    if task.n_channels in (7, 21):\n        return {'view': 'grid'}\n    return {'view': 'obs'}", "n_channels"),
    ("    return {'view': 'obs', 'd': {7: 32, 21: 64}.get(task.n_channels, 16)}", "lookup"),
    ("    return {'view': 'obs', 'd': TABLE[task.n_channels]}", "lookup"),
    ("    match task.n_channels:\n        case 7:\n            return {'view': 'grid'}\n    return {'view': 'obs'}", "match"),
    ("    name = 'ETTh1'\n    return {'view': 'obs', 'n': name}", "dataset name"),
    ("    return {'view': 'obs', 'recipe': 'physionet'}", "dataset name"),
    ("    TABLE.append(1)\n    return {'view': 'obs'}", "mutable global"),
    ("    import os\n    return {'view': 'obs'}", "os"),
    ("    return {'view': 'obs', 'r': torch.rand(1).item()}", "torch.rand"),
    ("    return {'view': 'obs', 'x': task.to_dict()}", "to_dict"),
    ("    return {'view': 'obs', 'x': task.__dict__}", "__dict__"),
    ("    global TABLE\n    return {'view': 'obs'}", "global"),
])
def test_config_violations(tmp_path, body, needle):
    src = HEAD + "TABLE = {7: 1, 21: 2}\n\ndef config(task):\n" + body + "\n"
    rep = check(tmp_path, src)
    assert not rep.ok, body
    assert any(needle in e for e in rep.errors), rep.format()


def test_build_model_fingerprint(tmp_path):
    src = ("import torch\n\ndef config(task):\n    return {'view': 'obs'}\n\n"
           "def build_model(cfg, task):\n    if task.n_channels == 7:\n        return torch.nn.Linear(2, 9)\n"
           "    return torch.nn.Linear(1, 9)\n")
    rep = check(tmp_path, src)
    assert any("n_channels" in e for e in rep.errors)


def test_build_model_slicing_allowed(tmp_path):
    src = ("import torch\n\ndef config(task):\n    return {'view': 'obs'}\n\n"
           "def build_model(cfg, task):\n    w = torch.zeros(4, 128)[:, :task.n_channels]\n"
           "    return torch.nn.Linear(w.shape[1], 9)\n")
    assert check(tmp_path, src).ok


def test_synthetic_batches_fingerprint(tmp_path):
    src = (HEAD + "def config(task):\n    return {'view': 'obs'}\n\n"
           "def synthetic_batches(cfg, task, rng):\n    if task.horizon == 96:\n        yield None\n")
    rep = check(tmp_path, src)
    assert any("horizon" in e for e in rep.errors)


# ------------------------------------------------------------------ runtime purity

def mod(fn):
    return types.SimpleNamespace(config=fn)


SPECS = [TaskSpec("regular", 7, 96.0, 96.0, views=("grid", "obs"), max_obs_per_window=1024, max_queries_per_window=672),
         TaskSpec("irregular", 37, 1.0, 0.5, views=("obs",), max_obs_per_window=512, max_queries_per_window=128)]


def test_runtime_good():
    assert check_config_purity(mod(lambda t: {"view": "obs", "d": 64 if t.n_channels < 64 else 32}), SPECS) == []


def test_runtime_nondeterministic():
    import random

    errs = check_config_purity(mod(lambda t: {"view": "obs", "r": random.random()}), SPECS)
    assert any("not deterministic" in e for e in errs)


def test_runtime_not_json():
    errs = check_config_purity(mod(lambda t: {"view": "obs", "f": {1, 2}}), SPECS)
    assert any("failed" in e for e in errs)
    errs = check_config_purity(mod(lambda t: {"view": "obs", "x": float("nan")}), SPECS)
    assert errs


def test_runtime_bad_view():
    errs = check_config_purity(mod(lambda t: {"view": "grid"}), SPECS)
    assert any("'view'" in e for e in errs)
    errs = check_config_purity(mod(lambda t: {"d": 1}), SPECS)
    assert any("'view'" in e for e in errs)


def test_runtime_raises_on_perturbed_spec():
    def cfg(t):
        if t.n_channels > 40:
            raise ValueError("too wide")
        return {"view": "obs"}

    errs = check_config_purity(mod(cfg), SPECS)
    assert any("too wide" in e for e in errs)
    assert check_config_purity(mod(cfg), SPECS, perturb=False) == []


def test_runtime_too_large():
    errs = check_config_purity(mod(lambda t: {"view": "obs", "x": list(range(5000))}), SPECS)
    assert any("16 KB" in e for e in errs)


def test_param_cap_and_count():
    import torch

    shared = torch.nn.Linear(10, 10)
    assert count_params(torch.nn.Sequential(shared, shared)) == 110

    def build(cfg, task):
        return torch.nn.Linear(cfg["d"], 9)

    small = types.SimpleNamespace(config=lambda t: {"view": "obs", "d": 4}, build_model=build)
    counts, errs = check_param_cap(small, SPECS)
    assert errs == [] and set(counts.values()) == {45}
    big = types.SimpleNamespace(config=lambda t: {"view": "obs", "d": 3_000_000}, build_model=build)
    _, errs = check_param_cap(big, SPECS)
    assert any("25 M cap" in e for e in errs)


def test_template_runtime_on_default_specs():
    from tsarena.validate import validate_runtime

    rep = validate_runtime(TEMPLATE, default_specs())
    assert rep.ok, rep.format()
