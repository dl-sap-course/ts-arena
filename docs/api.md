# Submission API

*Version 1.0. Source of truth: the docstrings in `tsarena/api.py`, `tsarena/views.py` and `tsarena/loop.py`.*

This page is the contract between your code and the training loop. Read it after [quickstart.md](quickstart.md); recipes that use it are in [cookbook.md](cookbook.md).

## Layout

```
submission/model.py          required: config(task), build_model(cfg, task); optional hooks
submission/*.py              optional helper modules (relative imports)
submission/design_card.yaml  required: your design choices
team.yaml                    required: pseudonym and member ids issued by the course team
ATTRIBUTION.md               credits for adapted code
LICENSE                      MIT, your team as holder
docs/architecture.md         optional: architecture page for the leaderboard (never given to the sandbox)
docs/**/*.png|jpg|webp|csv|json  optional: its figures and data
```

The upload is a zip of these paths ([quickstart.md § 7](quickstart.md#7-submit)). For the run, the evaluator keeps only `submission/` and `team.yaml`.

## Types (`tsarena.api`)

`QUANTILE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)`. Fixed.

**`TaskSpec`** (frozen; the only task information your code receives):

| Field | Meaning |
| --- | --- |
| `regime` | `"regular"` or `"irregular"` (bridge tasks are `"irregular"`) |
| `n_channels` | number of channels |
| `context_length` | steps (regular) or time span in normalized units (irregular) |
| `horizon` | steps (regular) or largest query offset (irregular) |
| `quantile_levels` | `QUANTILE_LEVELS` |
| `views` | `("grid", "obs")` on regular tasks, `("obs",)` on irregular tasks |
| `max_obs_per_window` | upper bound on context observations per window (a power of two) |
| `max_queries_per_window` | upper bound on queries per window |
| `max_epochs` | epoch cap of a fit, the training budget ([§ Training budget](#training-budget)); the same for every task of a regime |
| `train_budget_s`, `predict_budget_s` | time caps of a fit and of prediction, in seconds; the same for every task of a regime |

**`ObsBatch`** (every task): padded observation sets, with B windows, N context slots and M query slots.

| Field | Meaning |
| --- | --- |
| `ctx_t [B, N]` | context times (< 0) |
| `ctx_c [B, N]` | channel index |
| `ctx_v [B, N]` | value (z-units) |
| `ctx_mask [B, N]` | True = real |
| `q_t [B, M]` | query times (≥ 0) |
| `q_c [B, M]`, `q_mask [B, M]` | query channel and mask |
| `target [B, M]` | None at predict time |

**`GridBatch`** (regular tasks): `x [B, L, C]` (0 where missing), `mask [B, L, C]`, `target [B, H, C]`, `target_mask [B, H, C]`.

**Output:** `ObsBatch → [B, M, Q]`, `GridBatch → [B, H, C, Q]`, Q = 9, ordered as `QUANTILE_LEVELS`.

Units: values are z-scored with the training split's per-channel statistics. You predict in z-units. Times are relative to the forecast origin.

## Functions you write

```python
def config(task: TaskSpec) -> dict
```
Returns a JSON-serializable dict with `"view"` (`"obs"` or `"grid"`, in `task.views`). The loop reads the keys below; all are optional. Other keys are passed to your code untouched.

| Key | Default | Meaning |
| --- | --- | --- |
| `batch_size` | `32` | |
| `lr` | `1e-3` | |
| `weight_decay` | `0.01` | |
| `grad_clip` | `1.0` | |
| `amp` | `True` | bf16 autocast; used only on GPUs with native bf16 (compute capability ≥ 8.0), so the course runner's GTX 960 trains in fp32 |
| `patience` | `10` | validations without a better validation WQL before training stops; with the default cadence it counts epochs ([§ Training budget](#training-budget)) |
| `max_epochs` | `None` | train at most this many epochs; it can only lower the task's cap (`task.max_epochs`) |
| `val_per_epoch` | `1` | validations per epoch (1 to 20); `patience` then counts these validations |
| `val_every_s` | `None` | validate every this many seconds (and at each epoch end) instead of the default cadence |
| `synthetic_ratio` | `0.0` | |
| `synthetic_warmup` | `0.0` | |
| `val_batch_size` | `256` | |
| `ema` | `0.0` | EMA decay; validation and `best.pt` use the EMA weights |
| `grad_accum` | `1` | micro-batches per optimizer step |

Rules for `config`:

- deterministic, no I/O;
- only `TaskSpec` fields through arithmetic and thresholds (no exact-value tests except `n_channels == 1`);
- only literals, locals, module-level constants, `math` and simple builtins;
- at most 16 KB of JSON.

```python
def build_model(cfg: dict, task: TaskSpec) -> torch.nn.Module
```
`forward(batch)` takes an `ObsBatch` or a `GridBatch` (the view you chose) and returns the quantiles. Keep all state in `state_dict`: predict rebuilds the model from `cfg`, `task` and the saved weights. At most 25 M parameters.

Optional hooks:

```python
def loss(pred, target, mask) -> Tensor            # default: 2 × mean pinball loss = WQL in z-units
def configure_optimizers(model, cfg) -> (optimizer, lr_multiplier)
    # lr_multiplier(p) maps training progress p in [0, 1] to a factor; default AdamW, warmup to p = 0.05, cosine
def synthetic_batches(cfg, task, rng) -> Iterator[ObsBatch | GridBatch]
    # used with probability cfg["synthetic_ratio"] per step, or only while p < cfg["synthetic_warmup"];
    # rng is a numpy Generator seeded by the loop; its windows count toward the epoch cap, its time toward the time cap
def augment(batch, rng, progress) -> ObsBatch | GridBatch
    # real training batches only (never synthetic, validation or test); same type, consistent shapes,
    # bool masks; same static rules as synthetic_batches (no file, network or time use, no dataset names)
def train_step(model, batch, optimizer, loss_fn, progress) -> float
    # replaces the default step; batch is on the device; loss_fn(pred, batch) is the default step's loss;
    # must call optimizer.step(). The loop keeps the clock, lr, EMA, validation, early stopping and the
    # caps; it does not autocast or clip gradients for a custom step, and refuses grad_accum
```

Recipes for every hook and switch, and for `tsarena sweep` (hyper-parameter search on validation only): [cookbook.md](cookbook.md).

## Training budget

The binding values are in [RULES.md § 6](../RULES.md#6-compute). A fit has two caps and stops at whichever comes first.

| Item | What the loop does |
| --- | --- |
| Epoch cap (the budget) | `task.max_epochs` passes over the training windows, counted in windows seen. Synthetic windows count too. Batch size does not change the amount of training: a larger batch takes fewer steps. Stop reason `epochs` |
| Time cap (safety stop) | `task.train_budget_s`. The loop stops before the step that would pass it. Stop reason `budget`. A fit longer than 1.2 × the cap fails with `BudgetExceeded`; the runner kills it at 1.2 × cap + 120 s |
| Progress `p` | The larger of the time fraction and the epoch fraction, in [0, 1]. It is passed to `lr_multiplier`, `augment` and `train_step` and compared with `synthetic_warmup`. On a run that stops at the epoch cap it is the epoch fraction |
| Validation | By default once per epoch (`val_per_epoch` times per epoch if set), or after 1/20 of the time cap, whichever comes first. `val_every_s` sets a time cadence instead; epoch ends then also validate |
| Early stopping | After `patience` validations without a better validation WQL. Stop reason `early_stop`. With the default cadence, `patience` counts epochs, as in most papers: the validations after 1/20 of the time cap (slow machines) can still keep a better checkpoint, but they never count toward patience |
| Fewer epochs | `config()` may set `max_epochs` below the task's cap, for example to follow a paper's recipe. A larger value has no effect |
| Checkpoint | The weights with the best validation WQL, after a last validation at the stop |

`train_stats.json`, next to `best.pt` in the checkpoint folder, records each fit:

| Field | Meaning |
| --- | --- |
| `stop_reason` | `epochs`, `budget`, `early_stop`, `max_steps` (local `--max-steps` runs only), `no_training_targets`, `no_trainable_params` |
| `windows_seen`, `epochs_seen`, `max_epochs`, `max_epochs_task` | training windows seen (synthetic included), the same in epochs, the cap applied (the lower of the task's and your `config()`'s) and the task's cap |
| `steps`, `train_s`, `budget_s` | optimizer steps, seconds used, time cap |

`tsarena run --local` prints the stop reason as `stop` in each result line. Check that your runs stop with `epochs` or `early_stop`. A run that stops with `budget` on the reference GPU trains fewer epochs than allowed; make the model or its validation faster ([cookbook.md](cookbook.md)).

## Helpers (`tsarena.views`)

| Helper | Use |
| --- | --- |
| `obs_to_grid(batch, n_channels, n_bins, t_min, t_max)` | bin an `ObsBatch` into a grid and mask, so grid models run on irregular tasks |
| `grid_to_queries(grid, batch, t_min, t_max)` | read `[B, M, Q]` query outputs from a grid output |
| `sort_quantiles(pred)` | sort the quantile axis |
| `pinball(pred, target, mask, levels)` | the default loss |

## Building blocks (`tsarena.blocks`)

Standard components to compose: masked attention and Transformer blocks, continuous time encodings,
tokenizers (observation triplets, grid patches), RevIN, quantile heads, losses and
helpers. The template is built from them. Catalogue with one snippet per block: [blocks.md](blocks.md).

## Allowed imports

torch (except `torch.hub`, `torch.utils.model_zoo`, `torch.utils.cpp_extension`, `torch.package`, `torch.multiprocessing`, `torch.distributed`), numpy, scipy, einops, pandas (no `read_*`), scikit-learn, torchdiffeq, `tsarena.api`, `tsarena.views`, `tsarena.blocks`, and from the standard library: `math`, `cmath`, `random`, `typing`, `dataclasses`, `functools`, `itertools`, `collections`, `abc`, `enum`, `numbers`, `operator`, `copy`, `warnings`, `statistics`, `__future__`.

`mamba_ssm` is not allowed: its CUDA kernels are not built for the reference GPU (compute capability 5.2). `tsarena.blocks.Mamba` has the same arguments in plain PyTorch ([blocks.md](blocks.md#mamba-tsarenablocksssm)). No package that needs compiled CUDA or C++ extensions is allowed, for the same reason.

Everything else is rejected, explicitly including `transformers`, `chronos`, `huggingface_hub`, `timm`, `os`, `sys`, `pathlib`, `subprocess`, `socket`, `requests`, `urllib`, `http`, `multiprocessing`, `threading`, `ctypes`, `pickle`, `importlib`, `inspect`, `shutil`, `base64`, `zlib`, `time` and `datetime`.

## Design card

`submission/design_card.yaml`, schema version 1:

| Key | Allowed values |
| --- | --- |
| `schema_version` | `1` |
| `name` | free text, ≤ 60 characters |
| `view` | `{regular: obs\|grid, irregular: obs}` |
| `tokenizer` | `observation` (one token per observation), `patch`, `latent` (latent tokens that read the input), `grid_bins`, `channel` (one token per channel), `none` |
| `time_encoding` | `sinusoidal`, `learned`, `rotary`, `relative_bias`, `index`, `none` |
| `backbone` | `transformer`, `recurrent`, `state_space`, `convolutional`, `mlp`, `linear`, `graph`, `neural_ode`, `hybrid`, `none` |
| `head` | `quantile`, `mixture`, `flow`, `diffusion`, `point` |
| `loss` | `pinball`, `crps`, `nll`, `mse`, `mae` |
| `normalization` | `global` (the loop's z-scoring only), `instance`, `revin`, `none` |
| `synthetic` | `{used: bool, family: short text, ratio: 0..1}` |
| `params_declared` | `{regular: n, irregular: n}`, the maximum over tasks |
| `notes` | `{key: text}` |
| `inspired_by` | list of arXiv ids or URLs |

The lists hold common choices only, and your model does not need to fit them: any key may be `other: <short description>` (or `other` with a `notes` entry).

The VM compares the card with your code:

- `view` with what `config` returns;
- `synthetic.used` with the presence of `synthetic_batches`;
- `params_declared` with the measured count (within a factor 1.25). The leaderboard shows the measured count.

## Architecture page

Optional. `docs/architecture.md` describes your model. After review by the course team, it appears behind an "Architecture" button on your leaderboard row. Example: `template/docs/architecture.md`.

This section covers the format. Sizes, content, review and sandbox rules are in [RULES.md § 5.1](../RULES.md#51-architecture-page).

| Element | Syntax | Note |
| --- | --- | --- |
| Text | Markdown (headings, lists, tables, code blocks, links) | raw HTML is shown as text, not rendered |
| Math | `$...$` inline, `$$...$$` display (LaTeX) | |
| Diagram | a ` ```mermaid ` code block | flowcharts, sequence diagrams and the other Mermaid types |
| Plot | a ` ```vega-lite ` code block with a Vega-Lite JSON spec | data inline (`"data": {"values": [...]}`) or from a CSV or JSON asset by file name (`"data": {"asset": "curve.csv"}`); any `"url"` or `"href"` key is rejected (nothing remote is fetched) |
| Figure | `![caption](figures/attention.png)` | PNG, JPEG or WebP in `docs/`; the board resolves it by file name, so names must be distinct; external images are never fetched |
| Not allowed | SVG, HTML files, other file types in `docs/`, Markdown files other than `docs/architecture.md` | `validate` reports them |

- `docs/architecture.md` must be UTF-8 text.
- `docs/` is not counted in the 2 MB code cap; it has its own limits ([RULES.md § 5](../RULES.md#5-submission-quota-and-nomination)).
