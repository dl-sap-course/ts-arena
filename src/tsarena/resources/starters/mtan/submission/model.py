"""mTAN-style set starter (Shukla and Marlin, ICLR 2021, arXiv 2101.10318), written from the paper.

Observations are (t, channel, value) triplets. A learned time embedding (one linear and several
sinusoidal features) feeds multi-time attention: K learned reference times attend over the
observations (keys = time embedding, values = value and channel embedding). A Transformer layer
mixes the reference points; a decoder attends from each query (time embedding + channel embedding)
to the reference points, and a head outputs 9 quantiles. Obs view on every task. Times are divided
by the context span, so the same model works in steps (regular) and normalized units (irregular).
"""

import torch
from torch import nn


def config(task):
    d = 64 if task.n_channels <= 100 else 96
    return {"view": "obs", "d_model": d, "d_time": 32, "n_ref": 32, "n_heads": 4, "batch_size": 32, "lr": 1e-3}


class TimeEmbed(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(1, 1)
        self.per = nn.Linear(1, d - 1)

    def forward(self, t):  # [..] -> [.., d]
        t = t.unsqueeze(-1)
        return torch.cat([self.lin(t), torch.sin(self.per(t))], -1)


class MTANSet(nn.Module):
    def __init__(self, cfg, task):
        super().__init__()
        d, dt, K, h = cfg["d_model"], cfg["d_time"], cfg["n_ref"], cfg["n_heads"]
        self.C, self.Q = task.n_channels, len(task.quantile_levels)
        self.span = float(task.context_length)
        self.temb = TimeEmbed(dt)
        self.ref = nn.Parameter(torch.linspace(-1.0, 0.0, K))
        self.chan = nn.Embedding(self.C, d)
        self.val = nn.Linear(2, d)
        self.q_enc = nn.Linear(dt, d)
        self.k_enc = nn.Linear(dt, d)
        self.enc_attn = nn.MultiheadAttention(d, h, batch_first=True)
        self.mix = nn.TransformerEncoderLayer(d, h, 2 * d, 0.0, batch_first=True, norm_first=True)
        self.dec_q = nn.Linear(dt + d, d)
        self.dec_k = nn.Linear(dt, d)
        self.dec_attn = nn.MultiheadAttention(d, h, batch_first=True)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, self.Q))
        self.d = d

    def forward(self, b):
        B = b.ctx_t.shape[0]
        t = b.ctx_t / self.span
        tq = b.q_t / self.span
        cc, qc = b.ctx_c.clamp(0, self.C - 1), b.q_c.clamp(0, self.C - 1)
        v = torch.stack([b.ctx_v, torch.ones_like(b.ctx_v)], -1)
        values = self.val(v) + self.chan(cc)  # [B, N, d]
        keys = self.k_enc(self.temb(t))
        ref = self.ref.unsqueeze(0).expand(B, -1)
        rq = self.q_enc(self.temb(ref))
        pad = ~b.ctx_mask
        empty = pad.all(1)  # windows without context: attend to a dummy slot
        pad = pad.clone()
        pad[empty, 0] = False
        h, _ = self.enc_attn(rq, keys, values, key_padding_mask=pad, need_weights=False)
        h = self.mix(h + rq)  # [B, K, d]
        qe = self.temb(tq)
        q = self.dec_q(torch.cat([qe, self.chan(qc)], -1))
        k = self.dec_k(self.temb(ref)) + h
        z, _ = self.dec_attn(q, k, h, need_weights=False)
        return self.head(torch.cat([z, self.chan(qc)], -1))  # [B, M, Q]


def build_model(cfg, task):
    return MTANSet(cfg, task)
