"""The cookbook's sampling-head (§ 13) and Mamba (§ 14) examples run as written: fit, predict, recheck."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from tsarena import loop, store

COOKBOOK = Path(__file__).resolve().parents[1] / "docs" / "cookbook.md"


def section_code(title: str) -> str:
    text = COOKBOOK.read_text()
    body = text.split(f"## {title}", 1)[1].split("\n## ", 1)[0]
    return re.search(r"```python\n(.*?)```", body, re.DOTALL).group(1)


CASES = {
    "13. Sampling heads (diffusion, flow matching)": (
        "irregular", ('\ndef config(task):\n    return {"view": "obs", "batch_size": 8, "val_batch_size": 64}\n\n'
                      "def build_model(cfg, task):\n    return FlowModel(task)\n")),
    "14. A Mamba encoder": (
        "regular", ('\ndef config(task):\n    return {"view": "grid", "batch_size": 8, "val_batch_size": 64}\n\n'
                    "def build_model(cfg, task):\n    return MambaModel(task, d=16, depth=2, patch=4)\n")),
}


@pytest.mark.parametrize("title", list(CASES))
def test_cookbook_example_runs(title, tmp_path):
    regime, tail = CASES[title]
    task = store.make_synthetic_task(tmp_path / "t", "cb", regime, n_windows=60)
    code = tmp_path / "sub"
    (code / "submission").mkdir(parents=True)
    (code / "submission" / "model.py").write_text(section_code(title) + tail)
    st = loop.fit(task, code, tmp_path / "ck", seed=0, budget_s=120, max_steps=6)
    assert np.isfinite(st["best_val_wql"])
    pred = loop.predict(task, code, tmp_path / "ck", tmp_path / "out", seed=0)
    q = store.read_pred(pred)["quantiles"]
    assert np.isfinite(q).all()
    rp = loop.recheck(task, code, tmp_path / "ck", tmp_path / "re", seed=0, frac=0.2, idx_seed=3)
    assert loop.recheck_compare(task, pred, rp)["ok"]
