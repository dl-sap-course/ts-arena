# Building blocks (`tsarena.blocks`)

*Version 1.0. Source of truth: the docstrings in `src/tsarena/blocks/`.*

Standard components you can compose in `submission/model.py`. They are ordinary `torch.nn.Module`s and
functions, written for this kit, tested on CPU (`tests/test_blocks_*.py`) and allowed by `tsarena validate`.
Use them as they are, subclass them, or copy them into your submission and change them. Kit code needs no
credit in `ATTRIBUTION.md`. The template ([`template/submission/model.py`](../template/submission/model.py))
is built from them. Recipes that combine them: [cookbook.md](cookbook.md).

```python
from tsarena.blocks import ObsTokenizer, CrossAttentionBlock, TransformerBlock, MonotoneQuantileHead, RevIN
```

**Conventions**

- Masks are bool with **True = real** (observation, token, query), like `ObsBatch.ctx_mask`. This is the opposite of
  `torch.nn.MultiheadAttention`'s `key_padding_mask`; the blocks convert internally.
- Padded entries never change the outputs at real entries.
- Values are in z-units (the loop's scaling). Times are in task units (steps on regular tasks, normalized units on
  irregular tasks); blocks that take `scale` or `time_scale` divide by it first. Use `task.context_length`.
- Quantile outputs end with an axis of size Q = 9, ordered as `QUANTILE_LEVELS`.
- Shapes: B windows, N context slots, M queries, T tokens, d model width, H heads, L context steps, C channels.

## Catalogue

| Module | Block | In → out |
| --- | --- | --- |
| `attention` | `MaskedMultiheadAttention` | q [B, M, d], kv [B, N, d], key_mask [B, N], bias [B, H, M, N] → [B, M, d] |
| | `TransformerBlock` | x [B, T, d], mask [B, T] → [B, T, d] (pre-norm, dropout) |
| | `CrossAttentionBlock` | q [B, M, d], ctx [B, N, d], ctx_mask [B, N] → [B, M, d] |
| `time` | `SinusoidalTimeEncoding`, `LearnedFourierTime`, `Time2Vec` | t [...] → [..., dim] |
| `embed` | `ChannelEmbedding` | c [...] → [..., dim] |
| | `ObsTokenizer` | (t, c, v, mask) [B, N] → [B, N, d]; `.query(t, c)` → [B, M, d] |
| | `GridPatchEmbedding` | x, mask [B, L, C] → tokens [B, C, P, d], patch mask [B, C, P], patch times [P] |
| | `pad`, `unpad` | list of [n_i, ...] ↔ padded [B, N, ...] + mask |
| `norm` | `RevIN` | grid [B, L, C] or obs [B, N] → normalized + stats; inverse on [.., Q] outputs |
| | `MaskedLayerNorm` | x [..., T, d], mask → same, padded tokens 0 |
| `heads` | `QuantileHead` | [..., d] → [..., Q] |
| | `MonotoneQuantileHead` | [..., d] → [..., Q], never crossing |
| | `obs_to_grid_order`, `grid_to_obs_order` | [B, H*C, Q] ↔ [B, H, C, Q] |
| `sampling` | `fixed_noise` | shape → repeatable standard normal noise |
| | `samples_to_quantiles` | samples [S, ...] → [..., Q], sorted |
| `ssm` | `Mamba` | x [B, L, d], mask [B, L] → [B, L, d] (same arguments as `mamba_ssm.Mamba`) |
| | `MambaBlock` | x [B, L, d], mask [B, L] → [B, L, d] (pre-norm residual, optional backward scan) |
| | `selective_scan` | the scan itself (u, delta, A, B, C, D) |
| `losses` | `pinball`, `crps_from_quantiles`, `mse_on_median`, `weighted_horizon_loss` | scalar |
| `utils` | `count_params`, `gather_queries`, `time_to_index`, `make_padding_mask` | |

## Attention (`tsarena.blocks.attention`)

**`MaskedMultiheadAttention(d_model, n_heads, dropout=0.0)`**: masked keys get zero weight. `attn_bias` is
added to the logits (e.g. a learned time-distance bias). A query with no real key returns zeros, not NaN.

```python
att = MaskedMultiheadAttention(64, 4)
h = att(q_tokens, ctx_tokens, key_mask=b.ctx_mask)                  # [B, M, 64]
h = att(q_tokens, ctx_tokens, b.ctx_mask, attn_bias=-dist.abs()[:, None])  # bias [B, 1, M, N]
```

**`TransformerBlock(d_model, n_heads, ff_mult=4, dropout=0.1)`**: x + attn(LN(x)), then x + FFN(LN(x)).
Padded positions are zeroed in the output.

```python
blocks = nn.ModuleList(TransformerBlock(64, 4) for _ in range(2))
for blk in blocks:
    x = blk(x, mask)                                                 # [B, T, 64]
```

**`CrossAttentionBlock(d_model, n_heads, ff_mult=4, dropout=0.1)`**: queries attend to a context set, then
a feed-forward layer. Use it to decode queries from context tokens, or to let latent tokens read a large context.

```python
dec = CrossAttentionBlock(64, 4)
h = dec(tok.query(b.q_t, b.q_c), ctx, b.ctx_mask)                    # [B, M, 64]
```

## Time (`tsarena.blocks.time`)

All take real-valued times, so they work for any spacing.

**`SinusoidalTimeEncoding(dim, min_period=1e-2, max_period=1e2, scale=1.0)`**: fixed sinusoids, no parameters.

```python
enc = SinusoidalTimeEncoding(16, scale=task.context_length)
f = enc(b.ctx_t)                                                     # [B, N, 16]
```

**`LearnedFourierTime(dim, max_freq=64.0, scale=1.0)`**: sinusoids with learned frequencies and phases.

```python
enc = LearnedFourierTime(16, scale=task.context_length)
f = enc(b.q_t)                                                       # [B, M, 16]
```

**`Time2Vec(dim, scale=1.0)`**: one linear and dim − 1 learned periodic features.

```python
f = Time2Vec(16, scale=task.context_length)(b.ctx_t)                # [B, N, 16]
```

## Embeddings and tokenizers (`tsarena.blocks.embed`)

**`ChannelEmbedding(n_channels, dim)`**: a learned vector per channel. Indices are clamped, so padded slots never raise.

```python
e = ChannelEmbedding(task.n_channels, 64)(b.ctx_c)                   # [B, N, 64]
```

**`ObsTokenizer(n_channels, d_model, time_dim=16, time_scale=1.0, time_enc=None)`**: triplets (t, c, v) → value +
time + channel embeddings. `.query(t, c)` builds query tokens with a learned query vector in place of the value.

```python
tok = ObsTokenizer(task.n_channels, 64, time_scale=task.context_length)
ctx = tok(b.ctx_t, b.ctx_c, b.ctx_v, b.ctx_mask)                     # [B, N, 64], padded slots 0
q = tok.query(b.q_t, b.q_c)                                          # [B, M, 64]
```

**`GridPatchEmbedding(patch_len, stride, d_model)`**: channel-independent patches of a `GridBatch`. Each patch is
embedded from its masked values and its mask. The end is zero-padded (masked) when L does not fit.

```python
pe = GridPatchEmbedding(16, 8, 64)
tokens, patch_mask, patch_t = pe(b.x, b.mask)                        # [B, C, P, 64], [B, C, P], [P]
x = tokens.flatten(0, 1)                                             # channel-independent: [B*C, P, 64]
```

**`pad(seqs, value=0.0)`, `unpad(x, mask)`**: ragged lists ↔ padded tensors with a mask.

```python
x, mask = pad([torch.randn(3, 8), torch.randn(5, 8)])                # [2, 5, 8], [2, 5]
seqs = unpad(x, mask)
```

## Normalization (`tsarena.blocks.norm`)

**`RevIN(n_channels, affine=True, eps=1e-5)`**: reversible instance normalization with masked statistics per
(window, channel). A channel with fewer than 2 observations keeps std 1 (and mean 0 if empty). The inverse accepts a
trailing quantile axis.

```python
rv = RevIN(task.n_channels)
# grid view
x, stats = rv.normalize(b.x, b.mask)                                 # [B, L, C]
pred = rv.denormalize(model_out, stats)                              # [B, H, C, Q] back to z-units
# obs view
v, stats = rv.normalize_obs(b.ctx_v, b.ctx_c, b.ctx_mask)            # [B, N]
pred = rv.denormalize_obs(model_out, b.q_c, stats)                   # [B, M, Q]
```

**`MaskedLayerNorm(d_model)`**: LayerNorm per token whose padded tokens stay exactly 0 (clean sums and poolings).

```python
x = MaskedLayerNorm(64)(x, mask)
```

## Heads (`tsarena.blocks.heads`)

**`QuantileHead(d_in, n_quantiles=9, hidden=None)`**: linear (or one hidden layer) to Q values. They may cross; sort
them with `tsarena.views.sort_quantiles` if needed.

```python
pred = QuantileHead(64)(h)                                           # [B, M, 9]
```

**`MonotoneQuantileHead(d_in, levels=QUANTILE_LEVELS, hidden=None, min_gap=1e-4)`**: the median plus cumulative
softplus increments on each side, so quantiles never cross. Initialized to the spread of a standard normal.

```python
head = MonotoneQuantileHead(64, task.quantile_levels, hidden=64)
pred = head(h)                                                       # [B, M, 9], ascending
```

**`obs_to_grid_order(pred, H, C)`, `grid_to_obs_order(pred)`**: reshape between `[B, H*C, Q]` (the loop's regular query
order: query j is step j // C, channel j % C) and `[B, H, C, Q]`.

```python
grid_pred = obs_to_grid_order(pred, int(task.horizon), task.n_channels)  # [B, H, C, 9]
```

## Sampling helpers (`tsarena.blocks.sampling`)

For heads that draw samples at prediction time (diffusion, flow matching, VAEs). The runner re-predicts some test windows one at a time and compares them with the first predictions, so the samples must not depend on the global random state or on which windows share a batch. Full recipe: [cookbook.md § 13](cookbook.md#13-sampling-heads-diffusion-flow-matching).

**`fixed_noise(*shape, seed=0, device=None, dtype=float32)`**: standard normal noise, the same on every call and every machine. Give it a shape that does not depend on the batch, and slice or broadcast it.

```python
# in __init__: one noise bank per query slot
self.register_buffer("noise", fixed_noise(64, task.max_queries_per_window), persistent=False)
# in forward: the same noise for every window of the batch
x = self.noise[:, None, :M].expand(-1, B, -1)                        # [S, B, M]
```

**`samples_to_quantiles(samples, levels=QUANTILE_LEVELS, dim=0)`**: empirical quantiles along `dim` (linear interpolation, as `torch.quantile`, without its size limit), quantile axis last, sorted.

```python
pred = samples_to_quantiles(x, dim=0)                                # [S, B, M] -> [B, M, 9]
```

## Mamba (`tsarena.blocks.ssm`)

**`Mamba(d_model, d_state=16, d_conv=4, expand=2)`**: the Mamba-1 selective state-space layer ([Gu and Dao, 2023](https://arxiv.org/abs/2312.00752)) with the constructor and call of `mamba_ssm.Mamba`, written in plain PyTorch. `mamba_ssm` itself is not an allowed import: its CUDA kernels are not built for the reference GPU. This version loops over the sequence, so keep L to a few hundred tokens (patches, not raw steps). Code written for `mamba_ssm` needs only its import changed.

**`MambaBlock(d_model, d_state=16, d_conv=4, expand=2, bidirectional=False, dropout=0.0)`**: `x + Mamba(LayerNorm(x))`. `bidirectional=True` adds a second scan over the reversed sequence, for encoders that may look ahead. Padded tokens are identity steps of the scan: their values never change the outputs, and with trailing padding (as `pad` produces) the outputs equal those of the unpadded sequence.

```python
blocks = nn.ModuleList(MambaBlock(64, bidirectional=True) for _ in range(4))
for blk in blocks:
    h = blk(h, mask)                                                 # [B, T, 64]
```

## Losses (`tsarena.blocks.losses`)

`levels` is a sequence or a `TaskSpec`. Masks select the scored entries.

```python
def loss(pred, target, mask):                                        # optional hook in model.py
    return crps_from_quantiles(pred, target, mask)                   # = 2 x mean pinball = the loop default
```

| Function | Meaning |
| --- | --- |
| `pinball(pred, target, mask, levels, weight=None)` | mean pinball over levels and masked entries |
| `crps_from_quantiles(...)` | 2 × mean pinball: the CRPS approximation the leaderboard scores (WQL in z-units) |
| `mse_on_median(pred, target, mask, levels)` | MSE of the 0.5 quantile |
| `weighted_horizon_loss(pred, target, mask, q_t, horizon, weight_fn=None)` | per-query weight `weight_fn(q_t / horizon)`, normalized to mean 1 |

```python
# the loss(pred, target, mask) hook gets no query times: use this where the batch is at hand (a custom
# train_step hook)
l = weighted_horizon_loss(pred, b.target, b.q_mask, b.q_t, task.horizon, weight_fn=lambda r: 1 + r)
```

## Utilities (`tsarena.blocks.utils`)

```python
count_params(model)                                                  # distinct parameters, as the leaderboard counts
idx = time_to_index(b.q_t, 0.0, 1.0, int(task.horizon))              # continuous time -> step index
pred = gather_queries(grid_pred, idx, b.q_c)                         # [B, H, C, Q] -> [B, M, Q]
mask = make_padding_mask(lengths)                                    # [B, max_len], True = real
```
