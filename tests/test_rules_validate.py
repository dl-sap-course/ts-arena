"""Rules: the template passes; every banned pattern is rejected; size and binary caps hold."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from tsarena.validate import validate_submission

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "template"

MINIMAL = '''
from tsarena.api import TaskSpec
import torch

def config(task):
    return {"view": "obs"}

def build_model(cfg, task):
    return torch.nn.Linear(1, 9)
'''


@pytest.fixture
def repo(tmp_path):
    d = tmp_path / "repo"
    shutil.copytree(TEMPLATE, d)
    return d


def with_model(repo: Path, source: str) -> Path:
    (repo / "submission" / "model.py").write_text(source)
    return repo


def errors_of(repo: Path) -> list[str]:
    rep = validate_submission(repo)
    return rep.errors


def test_template_is_accepted(repo):
    rep = validate_submission(repo)
    assert rep.ok, rep.format()


def test_minimal_is_accepted(repo):
    assert errors_of(with_model(repo, MINIMAL)) == []


def test_missing_files(repo):
    (repo / "team.yaml").unlink()
    (repo / "submission" / "design_card.yaml").unlink()
    errs = errors_of(repo)
    assert any("team.yaml" in e for e in errs)
    assert any("design_card.yaml" in e for e in errs)


@pytest.mark.parametrize("stmt", [
    "import transformers", "from chronos import ChronosPipeline", "import huggingface_hub", "import timm",
    "import torch.hub", "from torch.hub import load", "from torch import hub", "import requests",
    "import urllib.request", "import http.client", "import socket", "import subprocess", "import os",
    "from os import system", "import ctypes", "import multiprocessing", "import time", "from time import monotonic",
    "import importlib", "import pickle", "import shutil", "import sys", "import pathlib", "import base64",
    "import zlib", "import threading", "import inspect", "import builtins", "import datetime",
    "import tsarena.store", "from tsarena import loop", "import some_unknown_package", "from torch import *",
])
def test_banned_imports(repo, stmt):
    errs = errors_of(with_model(repo, stmt + "\n" + MINIMAL))
    assert errs, stmt


@pytest.mark.parametrize("code", [
    "eval('1+1')", "exec('x=1')", "compile('1', 'f', 'eval')", "__import__('os')", "open('/data/x')",
    "globals()['a'] = 1", "getattr(torch, 'h' + 'ub')", "setattr(torch, 'x', 1)", "x = ().__class__.__bases__",
    "torch.load('w.pt')", "torch.save({}, 'w.pt')", "import numpy as np\nnp.load('a.npy')",
    "import numpy as np\nnp.fromfile('a')", "import pandas as pd\npd.read_csv('a.csv')", "y = (lambda: 0).__globals__",
    "z = __builtins__", "torch.utils.model_zoo.load_url('x')", "torch.hub.load('a', 'b')",
])
def test_banned_code(repo, code):
    errs = errors_of(with_model(repo, MINIMAL + "\n" + code + "\n"))
    assert errs, code


def test_literal_getattr_on_module_allowed(repo):
    assert errors_of(with_model(repo, MINIMAL + "\nACT = getattr(torch.nn, 'GELU')\n")) == []


def test_large_numeric_literal_rejected(repo):
    table = "TARGETS = [" + ", ".join(f"{i * 0.123:.3f}" for i in range(100)) + "]\n"
    assert any("literal with 100 numbers" in e for e in errors_of(with_model(repo, MINIMAL + table)))


def test_medium_literal_warns(repo):
    table = "T = [" + ", ".join(str(i) for i in range(30)) + "]\n"
    rep = validate_submission(with_model(repo, MINIMAL + table))
    assert rep.ok and any("30 numbers" in w for w in rep.warnings)


def test_many_constants_rejected(repo):
    body = "\n".join(f"A{i} = {i}.5" for i in range(2100))
    assert any("numeric constants" in e for e in errors_of(with_model(repo, MINIMAL + body)))


def test_long_string_rejected_and_base64_warned(repo):
    import base64
    import os

    blob = base64.b64encode(os.urandom(4000)).decode()  # > 4 KB
    assert any("string literal" in e for e in errors_of(with_model(repo, MINIMAL + f"B = '{blob}'\n")))
    small = base64.b64encode(os.urandom(150)).decode()
    rep = validate_submission(with_model(repo, MINIMAL + f"B = '{small}'\n"))
    assert rep.ok and any("base64" in w or "high-entropy" in w for w in rep.warnings)


def test_binary_files_rejected(repo):
    (repo / "submission" / "weights.npy").write_bytes(b"\x93NUMPY" + b"\x00" * 100)
    (repo / "submission" / "notes.txt").write_bytes(b"\x93NUMPY\x01\x00" + bytes(range(256)))  # renamed .npy
    (repo / "data.csv").write_text("1,2,3\n")
    (repo / "big.txt").write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\n")
    errs = errors_of(repo)
    assert any("weights.npy" in e for e in errs)
    assert any("notes.txt" in e and "binary" in e for e in errs)
    assert any("data.csv" in e for e in errs)
    assert any("big.txt" in e and "LFS" in e for e in errs)


def test_unknown_extension_rejected(repo):
    (repo / "submission" / "extra.sh").write_text("echo hi\n")
    assert any("extra.sh" in e for e in errors_of(repo))


def test_size_cap(repo):
    for i in range(12):
        (repo / f"notes{i}.md").write_text("word " * 40_000)  # 200 KB each, 2.4 MB total
    assert any("2 MB cap" in e for e in errors_of(repo))


def test_python_file_cap(repo):
    (repo / "submission" / "layers.py").write_text("# x\n" + "pass\n" * 60_000)
    assert any("200 KB" in e for e in errors_of(repo))


def test_relative_import_between_submission_files(repo):
    (repo / "submission" / "layers.py").write_text("import torch\n\ndef block(d):\n    return torch.nn.Linear(d, d)\n")
    assert errors_of(with_model(repo, "from .layers import block\nfrom . import layers\n" + MINIMAL)) == []


def test_team_yaml(repo):
    (repo / "team.yaml").write_text("team: 'x'\nmembers: ['alice@uni.it', '1234567']\nemail: a@b.c\n")
    errs = errors_of(repo)
    assert any("pseudonym" in e for e in errs)
    assert any("alice@uni.it" in e for e in errs)
    assert any("1234567" in e for e in errs)
    assert any("unknown keys" in e for e in errs)
    (repo / "team.yaml").write_text("team: 'Lag Llamas'\nmembers: ['m-a1b2', 'm-c3d4']\n")
    assert errors_of(repo) == []


def test_forward_state_assignment_warns(repo):
    src = MINIMAL + '''
class M(torch.nn.Module):
    def forward(self, batch):
        self.cache = batch
        return batch
'''
    rep = validate_submission(with_model(repo, src))
    assert rep.ok and any("self.cache" in w for w in rep.warnings)


def test_hook_arity(repo):
    assert any("loss()" in e for e in errors_of(with_model(repo, MINIMAL + "\ndef loss(pred, target):\n    return pred\n")))


def test_syntax_error(repo):
    assert any("syntax error" in e for e in errors_of(with_model(repo, "def config(:\n")))


def test_gitignored_data_dirs_are_not_checked(tmp_path):
    import shutil
    import subprocess
    from pathlib import Path

    from tsarena.validate import validate_submission

    tpl = Path(__file__).resolve().parents[1] / "template"
    repo = tmp_path / "repo"
    shutil.copytree(tpl, repo, ignore=shutil.ignore_patterns("__pycache__"))
    (repo / "tasks").mkdir()
    (repo / "tasks" / "x.npz").write_bytes(b"PK\x03\x04binary")
    (repo / ".gitignore").write_text("tasks/\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    rep = validate_submission(repo)
    assert not any("x.npz" in e for e in rep.errors), rep.errors
    (repo / ".gitignore").write_text("")
    rep = validate_submission(repo)
    assert any("x.npz" in e for e in rep.errors)


def _tpl_copy(tmp_path):
    import shutil
    from pathlib import Path

    tpl = Path(__file__).resolve().parents[1] / "template"
    repo = tmp_path / "repo"
    shutil.copytree(tpl, repo, ignore=shutil.ignore_patterns("__pycache__"))
    return repo


def test_docs_page_and_figures_allowed(tmp_path):
    from tsarena.validate import validate_submission

    repo = _tpl_copy(tmp_path)
    rep = validate_submission(repo)
    assert not any("docs/" in e for e in rep.errors), rep.errors


def test_docs_rules(tmp_path):
    from tsarena.validate import validate_submission

    repo = _tpl_copy(tmp_path)
    (repo / "docs" / "evil.svg").write_text("<svg><script>alert(1)</script></svg>")
    (repo / "docs" / "notes.md").write_text("# x")
    (repo / "docs" / "big.png").write_bytes(b"\x89PNG" + b"0" * (1024 * 1024 + 10))
    errs = " ".join(validate_submission(repo).errors)
    assert "evil.svg" in errs and "notes.md" in errs and "big.png" in errs
