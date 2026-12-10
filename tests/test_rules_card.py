"""Rules: design card schema and the template model's forward pass on both regimes."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from tsarena.api import QUANTILE_LEVELS, ObsBatch, TaskSpec
from tsarena.design_card import card_consistency, load_card, validate_card

TEMPLATE = Path(__file__).resolve().parents[1] / "template"


@pytest.fixture
def card():
    return load_card(TEMPLATE / "submission" / "design_card.yaml")


def test_template_card_valid(card):
    assert validate_card(card) == []


@pytest.mark.parametrize("change,needle", [
    ({"tokenizer": "magic"}, "tokenizer"),
    ({"backbone": "other"}, "needs a description"),
    ({"head": None}, "head"),
    ({"view": {"regular": "grid", "irregular": "grid"}}, "irregular"),
    ({"params_declared": {"regular": 3e7, "irregular": 1}}, "25 M"),
    ({"params_declared": "lots"}, "params_declared"),
    ({"synthetic": {"used": True, "family": "none", "ratio": 0.2}}, "family"),
    ({"synthetic": {"used": False, "family": ["gp"], "ratio": 0.0}}, "short text"),
    ({"synthetic": {"used": False, "family": "none", "ratio": 2.0}}, "ratio"),
    ({"colour": "blue"}, "unknown keys"),
    ({"name": "x" * 61}, "name"),
    ({"schema_version": 2}, "schema_version"),
])
def test_card_errors(card, change, needle):
    c = copy.deepcopy(card)
    c.update(change)
    errs = validate_card(c)
    assert any(needle in e for e in errs), errs


def test_card_missing_key(card):
    c = dict(card)
    del c["loss"]
    assert any("loss" in e for e in validate_card(c))


def test_card_other_forms(card):
    c = dict(card, backbone="other: state-space with learned decay")
    assert validate_card(c) == []
    c = dict(card, backbone="other", notes={"backbone": "Kalman filter layers"})
    assert validate_card(c) == []


def test_card_consistency(card):
    w = card_consistency(card, {"regular": "grid"}, True, {"regular": 1_000_000})
    assert any("view.regular" in x for x in w)
    assert any("synthetic" in x for x in w)
    assert any("params_declared" in x for x in w)
    assert card_consistency(card, {"regular": "obs", "irregular": "obs"}, False, {"regular": 32_000}) == []


def _load_template():
    import importlib.util

    spec = importlib.util.spec_from_file_location("template_model", TEMPLATE / "submission" / "model.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("task", [
    TaskSpec("regular", 3, 32.0, 8.0, views=("grid", "obs"), max_obs_per_window=128, max_queries_per_window=24),
    TaskSpec("irregular", 5, 1.0, 0.5, views=("obs",), max_obs_per_window=64, max_queries_per_window=12),
])
def test_template_forward_and_backward(task):
    torch.manual_seed(0)
    m = _load_template()
    model = m.build_model(m.config(task), task)
    B, N, M = 4, 20, 6
    mask = torch.rand(B, N) > 0.3
    mask[0] = False  # a window with no context must stay finite
    batch = ObsBatch(ctx_t=-torch.rand(B, N), ctx_c=torch.randint(0, task.n_channels, (B, N)),
                     ctx_v=torch.randn(B, N), ctx_mask=mask, q_t=torch.rand(B, M) * task.horizon,
                     q_c=torch.randint(0, task.n_channels, (B, M)), q_mask=torch.ones(B, M, dtype=torch.bool),
                     target=torch.randn(B, M))
    out = model(batch)
    assert out.shape == (B, M, len(QUANTILE_LEVELS))
    assert torch.isfinite(out).all()
    assert (out.diff(dim=-1) >= 0).all()  # monotone quantiles
    out.mean().backward()
