"""validate: augment / train_step arity and the purity rules applied to augment."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from tsarena.validate import HOOK_ARITY, validate_runtime, validate_submission

TEMPLATE = Path(__file__).resolve().parents[1] / "template"

BASE = '''
import torch

def config(task):
    return {"view": "obs"}

def build_model(cfg, task):
    return torch.nn.Linear(1, 9)
'''

GOOD_AUGMENT = '''
def augment(batch, rng, progress):
    """Random amplitude scaling (range grows with progress)."""
    scale = 1.0 + float(rng.uniform(-0.2, 0.2)) * progress
    return type(batch)(ctx_t=batch.ctx_t, ctx_c=batch.ctx_c, ctx_v=batch.ctx_v * scale, ctx_mask=batch.ctx_mask,
                       q_t=batch.q_t, q_c=batch.q_c, q_mask=batch.q_mask, target=batch.target * scale)

def train_step(model, batch, optimizer, loss_fn, progress):
    optimizer.zero_grad()
    loss = loss_fn(model(batch), batch)
    loss.backward()
    optimizer.step()
    return float(loss)
'''


@pytest.fixture
def repo(tmp_path):
    d = tmp_path / "repo"
    shutil.copytree(TEMPLATE, d)
    return d


def errors(repo: Path, source: str) -> list[str]:
    (repo / "submission" / "model.py").write_text(source)
    return validate_submission(repo, card=False).errors


def test_arity_registered():
    assert HOOK_ARITY["augment"] == 3 and HOOK_ARITY["train_step"] == 5


def test_good_hooks_accepted(repo):
    assert errors(repo, BASE + GOOD_AUGMENT) == []
    (repo / "submission" / "model.py").write_text(BASE + GOOD_AUGMENT)
    rt = validate_runtime(repo)
    assert not any("augment" in e or "train_step" in e for e in rt.errors), rt.errors


@pytest.mark.parametrize("body, needle", [
    ("    open('/data/test.npz')\n    return batch\n", "open"),
    ("    import numpy as np\n    np.load('x.npy')\n    return batch\n", "load"),
    ("    import time\n    rng.random(int(time.time()) % 3)\n    return batch\n", "time"),
    ("    import socket\n    return batch\n", "socket"),
    ("    if 'etth1' in str(batch):\n        return batch\n    return batch\n", "dataset name"),
])
def test_bad_augment_rejected(repo, body, needle):
    errs = errors(repo, BASE + "\ndef augment(batch, rng, progress):\n" + body)
    assert any(needle in e for e in errs), errs


def test_wrong_arity_rejected(repo):
    errs = errors(repo, BASE + "\ndef augment(batch, rng):\n    return batch\n"
                  "\ndef train_step(model, batch, optimizer, loss_fn):\n    return 0.0\n")
    assert any("augment() must take 3" in e for e in errs), errs
    assert any("train_step() must take 5" in e for e in errs), errs
