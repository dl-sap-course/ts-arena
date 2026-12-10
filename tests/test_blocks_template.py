"""The template is built from tsarena.blocks, passes validate, stays small, and fits on synthetic tasks."""

from pathlib import Path

import numpy as np
import pytest

from tsarena import loop, store, validate

TEMPLATE = Path(__file__).resolve().parents[1] / "template"


def test_template_uses_blocks_and_validates():
    assert "from tsarena.blocks import" in (TEMPLATE / "submission" / "model.py").read_text()
    rep = validate.validate_submission(TEMPLATE)
    assert rep.ok, rep.errors
    rt = validate.validate_runtime(TEMPLATE)
    assert rt.ok, rt.errors


def test_template_under_50k_params():
    mod = validate._load_module(TEMPLATE)
    counts, errs = validate.check_param_cap(mod)
    assert not errs and max(counts.values()) < 50_000


@pytest.mark.parametrize("regime", ["regular", "irregular"])
def test_template_fit_predict(tmp_path, regime):
    td = store.make_synthetic_task(tmp_path / "tasks", f"syn_{regime}", regime, missing=0.1 if regime == "regular" else 0.0)
    st = loop.fit(td, TEMPLATE, tmp_path / "ck", seed=0, budget_s=2.0)
    assert st["steps"] > 0 and np.isfinite(st["best_val_wql"])
    pred = store.read_pred(loop.predict(td, TEMPLATE, tmp_path / "ck", tmp_path / "out", seed=0))
    q = pred["quantiles"]
    assert np.isfinite(q).all() and (np.diff(q, axis=-1) >= 0).all()
