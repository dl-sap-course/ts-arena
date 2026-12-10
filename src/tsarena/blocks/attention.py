"""Masked attention blocks. Masks: bool, True = real token. Shapes use B batch, M query tokens,
N key tokens, d model width, H heads."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class MaskedMultiheadAttention(nn.Module):
    """Multi-head attention with a key mask and an optional additive bias.

    forward(q [B, M, d], kv [B, N, d], key_mask [B, N] bool or None, attn_bias broadcastable to
    [B, H, M, N] (added to the logits) or None) -> [B, M, d].

    Masked keys get zero weight. A query row with no real key returns zeros (no NaN).
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.h, self.dh = n_heads, d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, 2 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = float(dropout)

    def forward(self, q, kv, key_mask=None, attn_bias=None):
        B, M, _ = q.shape
        N = kv.shape[1]
        qh = self.q_proj(q).view(B, M, self.h, self.dh).transpose(1, 2)  # [B, H, M, dh]
        k, v = self.kv_proj(kv).view(B, N, 2, self.h, self.dh).permute(2, 0, 3, 1, 4)  # [B, H, N, dh] each
        bias = None
        empty = None
        if key_mask is not None:
            empty = ~key_mask.any(-1)  # [B]
            km = key_mask | empty.unsqueeze(-1)  # empty rows: attend to everything, zeroed below
            bias = torch.zeros(B, 1, 1, N, dtype=qh.dtype, device=q.device).masked_fill(~km[:, None, None, :], float("-inf"))
        if attn_bias is not None:
            bias = attn_bias.to(qh.dtype) if bias is None else bias + attn_bias.to(qh.dtype)
        o = F.scaled_dot_product_attention(qh, k, v, attn_mask=bias, dropout_p=self.dropout if self.training else 0.0)
        o = self.out(o.transpose(1, 2).reshape(B, M, -1))
        if empty is not None:
            o = o.masked_fill(empty[:, None, None], 0.0)
        return o


def _ffn(d: int, mult: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d, mult * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(mult * d, d))


class TransformerBlock(nn.Module):
    """Pre-norm self-attention block: x + attn(LN(x)), then x + FFN(LN(x)), with dropout.

    forward(x [B, T, d], mask [B, T] bool or None, attn_bias broadcastable to [B, H, T, T] or None)
    -> [B, T, d]. Padded positions are zeroed in the output and
    never attended to.
    """

    def __init__(self, d_model: int, n_heads: int, ff_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = MaskedMultiheadAttention(d_model, n_heads, dropout)
        self.ffn = _ffn(d_model, ff_mult, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None, attn_bias=None):
        h = self.norm1(x)
        x = x + self.drop(self.attn(h, h, mask, attn_bias))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x if mask is None else x * mask.unsqueeze(-1).to(x.dtype)


class CrossAttentionBlock(nn.Module):
    """Pre-norm cross-attention: queries attend to a context set, then a feed-forward layer.

    forward(q [B, M, d], ctx [B, N, d], ctx_mask [B, N] bool or None, attn_bias broadcastable to
    [B, H, M, N] or None) -> [B, M, d].
    A query whose context is empty keeps its input plus the feed-forward update (attention adds 0).
    """

    def __init__(self, d_model: int, n_heads: int, ff_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm_q, self.norm_kv, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = MaskedMultiheadAttention(d_model, n_heads, dropout)
        self.ffn = _ffn(d_model, ff_mult, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, ctx, ctx_mask=None, attn_bias=None):
        q = q + self.drop(self.attn(self.norm_q(q), self.norm_kv(ctx), ctx_mask, attn_bias))
        return q + self.drop(self.ffn(self.norm2(q)))
