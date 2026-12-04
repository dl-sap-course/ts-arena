"""tsarena.blocks.utils: parameter count, query gathering, padding masks; and validate accepts
`from tsarena.blocks import ...` in a submission."""

import torch
from torch import nn

from tsarena import validate
from tsarena.blocks import (
    count_params,
    gather_queries,
    make_padding_mask,
    time_to_index,
)


def test_count_params_shared_once():
    lin = nn.Linear(3, 4)
    m = nn.ModuleList([lin, lin, nn.Linear(4, 1)])
    assert count_params(m) == 16 + 5
    m[2].weight.requires_grad_(False)
    assert count_params(m, trainable_only=True) == 16 + 1


def test_gather_queries():
    out = torch.randn(2, 5, 3, 9)
    t_idx, c = torch.tensor([[0, 4, 2]]).expand(2, 3), torch.tensor([[1, 0, 2]]).expand(2, 3)
    g = gather_queries(out, t_idx, c)
    assert g.shape == (2, 3, 9)
    torch.testing.assert_close(g[1, 1], out[1, 4, 0])
    idx = time_to_index(torch.tensor([[0.0, 2.5, 99.0]]), 0.0, 1.0, 5)
    assert idx.tolist() == [[0, 2, 4]]


def test_make_padding_mask():
    m = make_padding_mask([2, 0, 3])
    assert m.tolist() == [[True, True, False], [False, False, False], [True, True, True]]
    assert make_padding_mask(torch.tensor([1]), 4).shape == (1, 4)


def test_validate_accepts_blocks_import():
    rep = validate.Report()
    src = "from tsarena.blocks import RevIN\nimport tsarena.blocks.attention\nfrom tsarena.blocks.heads import QuantileHead\n"
    validate.check_python("submission/helpers.py", src, rep, set())
    assert rep.ok, rep.errors
