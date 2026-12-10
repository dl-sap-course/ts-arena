"""Standard building blocks for submissions: `from tsarena.blocks import ...`.

Our own implementations of common components (attention, time encodings, tokenizers, normalization,
quantile heads, losses, sampling helpers, a Mamba layer). All are `torch.nn.Module`s or plain functions on tensors.

Conventions shared by every block:

- masks are bool with True = real entry (observation, token, query). This is the opposite of
  `torch.nn.MultiheadAttention`'s `key_padding_mask`; the blocks convert internally;
- padded entries never change the outputs at real entries;
- values are in the loop's z-units unless a block says otherwise; times are in the task's units
  (steps on regular tasks, normalized units on irregular tasks) unless divided by a `time_scale`;
- quantile outputs end with an axis of size Q = len(levels), ordered as `QUANTILE_LEVELS`.

Catalogue with one snippet per block: docs/blocks.md.
"""

from .attention import CrossAttentionBlock, MaskedMultiheadAttention, TransformerBlock
from .embed import (
    ChannelEmbedding,
    GridPatchEmbedding,
    ObsTokenizer,
    pad,
    unpad,
)
from .heads import (
    MonotoneQuantileHead,
    QuantileHead,
    grid_to_obs_order,
    obs_to_grid_order,
)
from .losses import crps_from_quantiles, mse_on_median, pinball, weighted_horizon_loss
from .norm import MaskedLayerNorm, RevIN
from .sampling import fixed_noise, samples_to_quantiles
from .ssm import Mamba, MambaBlock, selective_scan
from .time import LearnedFourierTime, SinusoidalTimeEncoding, Time2Vec
from .utils import count_params, gather_queries, make_padding_mask, time_to_index

__all__ = [
    "ChannelEmbedding",
    "CrossAttentionBlock",
    "GridPatchEmbedding",
    "LearnedFourierTime",
    "Mamba",
    "MambaBlock",
    "MaskedLayerNorm",
    "MaskedMultiheadAttention",
    "MonotoneQuantileHead",
    "ObsTokenizer",
    "QuantileHead",
    "RevIN",
    "SinusoidalTimeEncoding",
    "Time2Vec",
    "TransformerBlock",
    "count_params",
    "crps_from_quantiles",
    "fixed_noise",
    "gather_queries",
    "grid_to_obs_order",
    "make_padding_mask",
    "mse_on_median",
    "obs_to_grid_order",
    "pad",
    "pinball",
    "samples_to_quantiles",
    "selective_scan",
    "time_to_index",
    "unpad",
    "weighted_horizon_loss",
]
