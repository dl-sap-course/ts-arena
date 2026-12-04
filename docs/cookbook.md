# Cookbook

Short recipes for `submission/model.py`, and, in [§ 12](#12-experiments-tracking-and-teamwork), for running experiments as a team. Read [api.md](api.md) first: it is the contract. The rules are in [RULES.md](../RULES.md), and the components used here in [blocks.md](blocks.md). Every snippet assumes `import torch`, `from torch import nn` and `import math`.

## 1. Observation-view encoder (requires `tsarena.blocks`)

Works on every task. Each context observation becomes a token, and self-attention runs over the tokens. Then queries at (time, channel) cross-attend to the context.

```python
# requires tsarena.blocks
from tsarena.blocks import CrossAttentionBlock, MonotoneQuantileHead, ObsTokenizer, RevIN, TransformerBlock

def config(task):
    d = 64 if task.max_obs_per_window > 4096 else 128  # threshold, not a dataset test
    return {"view": "obs", "d": d, "heads": 4, "layers": 2, "batch_size": 32}

class ObsModel(nn.Module):
    def __init__(self, cfg, task):
        super().__init__()
        d, h = cfg["d"], cfg["heads"]
        span = float(task.context_length)
        self.revin = RevIN(task.n_channels)
        self.tok = ObsTokenizer(task.n_channels, d, time_scale=span)
        self.enc = nn.ModuleList(TransformerBlock(d, h) for _ in range(cfg["layers"]))
        self.dec = CrossAttentionBlock(d, h)
        self.head = MonotoneQuantileHead(d, task.quantile_levels)

    def forward(self, b):
        v, stats = self.revin.normalize_obs(b.ctx_v, b.ctx_c, b.ctx_mask)
        x = self.tok(b.ctx_t, b.ctx_c, v, b.ctx_mask)
        for blk in self.enc:
            x = blk(x, b.ctx_mask)
        q = self.tok.query(b.q_t, b.q_c, b.q_mask)
        q = self.dec(q, x, b.ctx_mask)
        return self.revin.denormalize_obs(self.head(q), b.q_c, stats)      # [B, M, Q]

def build_model(cfg, task):
    return ObsModel(cfg, task)
```

A context of N observations costs O(N²) per layer. Bound it with `task.max_obs_per_window`, for example with fewer layers or a smaller `d` above a threshold.

## 2. Grid-view model (regular tasks)

```python
from tsarena.api import GridBatch

class GridLinear(nn.Module):
    def __init__(self, cfg, task):
        super().__init__()
        self.L, self.H, self.Q = int(task.context_length), int(task.horizon), len(task.quantile_levels)
        self.lin = nn.Linear(2 * self.L, self.H * self.Q)     # values and mask

    def forward(self, b: GridBatch):
        B, L, C = b.x.shape
        z = torch.cat([b.x, b.mask.float()], 1).transpose(1, 2)              # [B, C, 2L]
        return self.lin(z).view(B, C, self.H, self.Q).transpose(1, 2)       # [B, H, C, Q]
```

`config` may return `"view": "grid"` on regular tasks only. Irregular tasks have `views == ("obs",)`.

## 3. A grid model on irregular tasks (`obs_to_grid`)

Bin the observation set into a grid over the context span and run the grid core. Then read each query from the horizon bin it falls in. This is what `starters/dlinear` does.

```python
from tsarena.api import GridBatch
from tsarena.views import grid_to_queries, obs_to_grid

def forward(self, b):
    if isinstance(b, GridBatch):
        return self.core(b.x, b.mask)
    x, m = obs_to_grid(b, self.C, self.L, -self.ctx_span, 0.0)            # [B, L, C] each
    return grid_to_queries(self.core(x, m), b, 0.0, self.hor_span)        # [B, M, Q]
```

Choose the bin counts in `config` from `task.context_length`, `task.horizon` and `task.max_obs_per_window`, with thresholds and arithmetic.

## 4. Custom loss

```python
LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

def loss(pred, target, mask):                       # pred [..., Q], target and mask [...]
    lv = torch.tensor(LEVELS, device=pred.device)
    d = target.unsqueeze(-1) - pred
    pin = torch.maximum(lv * d, (lv - 1) * d).mean(-1)
    cross = torch.relu(pred[..., :-1] - pred[..., 1:]).sum(-1)     # penalize crossing quantiles
    m = mask.float()
    return (2 * pin * m + 0.1 * cross * m).sum() / m.sum().clamp_min(1)
```

Checkpoint selection and scoring still use WQL.

## 5. Augmentation (`augment`)

Applied to real training batches only, never to synthetic, validation or test batches. Keep the type, shapes, bool masks and channel indices; the loop checks them. `rng` is a seeded numpy Generator. `progress` is the budget fraction in [0, 1].

```python
def augment(batch, rng, progress):
    scale = float(rng.uniform(0.8, 1.2))            # random amplitude scaling, same for context and target
    if not hasattr(batch, "ctx_t"):                 # grid batch
        return type(batch)(x=batch.x * scale, mask=batch.mask, target=batch.target * scale,
                           target_mask=batch.target_mask)
    return type(batch)(ctx_t=batch.ctx_t, ctx_c=batch.ctx_c, ctx_v=batch.ctx_v * scale, ctx_mask=batch.ctx_mask,
                       q_t=batch.q_t, q_c=batch.q_c, q_mask=batch.q_mask, target=batch.target * scale)
```

`augment` follows the same static rules as `synthetic_batches`: no file, network or `time` use, and no dataset names.

## 6. Custom training step (`train_step`)

`train_step(model, batch, optimizer, loss_fn, progress) -> float` replaces the default step.

- The batch is already on the device. `loss_fn(pred, batch)` is the loss the default step would use.
- You must call `optimizer.step()`. The loop counts one step per call.
- The loop still owns the learning rate, EMA, validation, early stopping and the budget.
- The loop does **not** autocast: your step runs in fp32 unless you use `torch.autocast` yourself (bf16 needs no scaler).
- The loop does **not** clip gradients.
- `grad_accum` is refused with a custom step.

Example: clip gradients and add a small extra loss on the median.

```python
from tsarena.blocks import mse_on_median

def train_step(model, batch, optimizer, loss_fn, progress):
    optimizer.zero_grad()
    pred = model(batch)
    loss = loss_fn(pred, batch) + 0.1 * mse_on_median(pred, batch.target, _target_mask(batch))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.item()

def _target_mask(batch):
    return batch.q_mask if hasattr(batch, "q_mask") else batch.target_mask
```

`validate` requires exactly five positional parameters, so put settings in module constants or in `cfg`.

## 7. Loop switches: EMA, gradient accumulation

No code needed; set them in `config`:

```python
def config(task):
    return {"view": "obs",
            "ema": 0.999,               # validation and best.pt use the EMA weights
            "grad_accum": 2}            # 2 micro-batches per optimizer step
```

- EMA uses decay `min(ema, (1 + n) / (10 + n))` after n updates.
- With `grad_accum`, a step is one optimizer step, and the budget estimate covers all its micro-batches.
- Anything else (another optimizer trick, loss weighting over the horizon, ...) goes into `train_step` (§ 6) or `loss` (§ 4).

## 8. Curricula through `progress`

`progress` (the budget fraction) reaches `lr_multiplier`, `augment` and `train_step`. Example: a longer warm-up, then cosine.

```python
def configure_optimizers(model, cfg):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.05)
    def lr_mult(p):
        return p / 0.1 if p < 0.1 else 0.5 * (1 + math.cos(math.pi * (p - 0.1) / 0.9))
    return opt, lr_mult
```

In `train_step`, `progress` can switch objectives (for example, the auxiliary loss of § 6 only while `progress < 0.5`).

## 9. Synthetic pretraining warm-up inside the budget

`synthetic_batches` yields batches of your view. With `"synthetic_warmup": 0.2`, every step before 20 % of the budget is synthetic, and later steps use only real data. Add `"synthetic_ratio": 0.1` to keep mixing. Generation time counts toward the budget.

```python
from tsarena.api import ObsBatch

def synthetic_batches(cfg, task, rng):
    B, N, M, C = cfg["batch_size"], 128, 32, task.n_channels
    span, hor = float(task.context_length), float(task.horizon)
    while True:
        f = rng.uniform(0.5, 4.0, (B, 1)) / span
        ph = rng.uniform(0, 2 * math.pi, (B, 1))
        tc = -rng.uniform(0, span, (B, N))
        tq = rng.uniform(0, hor, (B, M))
        wave = lambda t: np.sin(2 * math.pi * f * t + ph)
        yield ObsBatch(ctx_t=torch.tensor(tc, dtype=torch.float32),
                       ctx_c=torch.as_tensor(rng.integers(0, C, (B, N))), ctx_v=torch.tensor(wave(tc), dtype=torch.float32),
                       ctx_mask=torch.ones(B, N, dtype=torch.bool), q_t=torch.tensor(tq, dtype=torch.float32),
                       q_c=torch.as_tensor(rng.integers(0, C, (B, M))), q_mask=torch.ones(B, M, dtype=torch.bool),
                       target=torch.tensor(wave(tq), dtype=torch.float32))
```

(`import numpy as np` at the top of the module.)

## 10. A sweep

Search overrides of `config(task)` on the **validation** split (the test split is never read):

```yaml
# sweep.yaml
mode: grid
space:
  lr: [1.0e-3, 3.0e-4]
  ema: [0, 0.999]
  batch_size: [32, 64]
```

```
tsarena sweep --code . --tasks tasks --space sweep.yaml --budget 120 --out arena_work/sweep
tsarena sweep --code . --tasks tasks --space sweep.yaml --mode random --trials 12 --budget 60
```

Random mode also takes `{choice: [...]}`, `{uniform: [a, b]}`, `{log_uniform: [a, b]}` and `{int_uniform: [a, b]}`. Outputs: `results.csv`, `results.md` and `best.json`. `best.json` holds the best overrides per task and across tasks, relative to a baseline trial: your own `config` without overrides.

## 11. Expressing the choice in `config(task)`

The sweep tells you *what* worked. `config` must express it as a rule over `TaskSpec` fields, never as per-dataset values. Use thresholds and arithmetic you can justify:

```python
def config(task):
    regular = task.regime == "regular"
    wide = task.n_channels > 100                      # "above 100 channels, a smaller width"
    long_ctx = task.max_obs_per_window > 2048
    return {"view": "grid" if regular else "obs",
            "d": 64 if wide else 128,
            "layers": 1 if long_ctx else 2,
            "ema": 0.999 if regular else 0.0,         # regime is a field, not a dataset
            "batch_size": max(8, min(64, 2 ** int(math.log2(max(1, 65536 // task.max_obs_per_window)))))}
```

Not allowed: `if task.n_channels == 21`, `{7: ..., 321: ...}[task.n_channels]`, `match task.horizon`, dataset names in strings, or anything that recognizes a dataset from its data ([RULES.md § 4](../RULES.md#4-forbidden)).

## 12. Experiments, tracking and teamwork

Strong models come from careful experiments: a clear question per run, one change at a time, several seeds, and conclusions no larger than the noise allows. Test your ideas on both regimes (at least one regular and one irregular task): a change that helps one regime and hurts the other is a finding too. The kit records every local run so that your comparisons come out of the runs, not out of memory.

**What happens by default.** Every `tsarena run --local` is a named run. For each task and seed it writes the training curves (training loss, learning rate, steps per second, validation WQL, best so far, GPU memory) and one line in a run index:

```
arena_work/runs/<run>/<task_id>/seed<s>/metrics.csv   curves
arena_work/runs/<run>/<task_id>/seed<s>/meta.json     who, note, config, overrides, code hash, kit version
arena_work/runs/index.jsonl                           one line per finished (task, seed): read by tsarena compare
```

Tracking runs on your machine only. The evaluator never uses it, and your `submission/` code never imports a tracking tool (`wandb` and file access are not allowed imports). It only observes: the same seed and steps give the same model with or without it.

**One experiment = one question.** Give each run a name and say what it tests. Change one thing at a time, and keep everything else equal (same tasks, seeds, budget and device):

```
tsarena run --local --code . --tasks ../tasks/ltsf_etth1_96_96 ../tasks/p3_ushcn --work ../arena_work \
    --seeds 0 1 2 --budget 120 --name base --note "nominated model as is"
tsarena run --local --code . --tasks ../tasks/ltsf_etth1_96_96 ../tasks/p3_ushcn --work ../arena_work \
    --seeds 0 1 2 --budget 120 --name no-monotone --set monotone_head=false --note "ablation: plain quantile head"
tsarena compare base no-monotone --work ../arena_work --ref base
```

`compare` prints a Markdown table: mean ± std over seeds per task, the ratio to the reference run, the overrides and the note. It warns when a run has fewer than 3 seeds, or when the runs were trained under different budgets, step caps or devices. Paste the table into your team notes. Options:
- `--metric val_wql` to decide, `--metric test_wql` (the default) to confirm. Choose on validation, and look at test only at the end.
- `--metric params`, `train_s` or `steps` to see what a change costs.
- `--last 5` for the five latest runs; `--who <name>` for one teammate's runs.

**Ablation switches instead of copies of the code.** `--set key=value` overrides keys of `config(task)` for one run, without editing the code. For an ablation, add a switch to `config` that defaults to your full model and read it in `build_model`:

```python
def config(task):
    return {"view": "obs", "d": 128, "monotone_head": True}   # the full model

def build_model(cfg, task):
    return Model(d=cfg["d"], monotone_head=cfg["monotone_head"])
```

Then `--set monotone_head=false` runs the ablation, and the nominated code stays one file. `--set-file exp.yaml` reads several overrides from a YAML file. Runs with overrides are experiments: `tsarena release` never uses them. Write the values you keep into `config(task)` as rules over `TaskSpec` fields ([§ 11](#11-expressing-the-choice-in-configtask)). To search many values, use a sweep ([§ 10](#10-a-sweep)).

**Curves.** With `pip install matplotlib`, `tsarena plot base no-monotone --task p3_ushcn --work ../arena_work` draws validation WQL and training loss against time for these runs (`arena_work/plots/curves.png`). Look at them before trusting a number. For example, a model still improving at the end of the budget wants a faster schedule, and a validation curve that rises early is overfitting.

**Working as a team.** Split the ideas between members, so each person owns some experiments. `--who` (default: your git `user.name`, or `$TSARENA_WHO`) records who ran what. Two ways to see everyone's runs:

| Way | How | Good for |
| --- | --- | --- |
| Shared folders (default, no account) | Each member sends their `arena_work/runs/` folder (a few hundred KB of CSV and JSON). Then `tsarena compare --work ../arena_work --work ../runs_from_bo --work ../runs_from_cy` | small teams, no extra tools |
| A shared W&B project (optional) | `pip install wandb`, `wandb login`, one member creates a W&B team, then everyone runs with `--log csv,wandb --wandb-entity <your W&B team> --wandb-project ts-arena` | live curves from several machines, a shared dashboard |

`--log tensorboard` (after `pip install tensorboard`) writes TensorBoard files under `arena_work/tb/`; `--log none` turns tracking off. Backends combine: `--log csv,wandb`.

**What tracking never sends.** It logs numbers (losses, WQL, timings, parameter counts) and your config: no data, no predictions, no checkpoints. Sharing `runs/` folders or a W&B project therefore shares no dataset files, which matters for ETT, whose licence forbids sharing derived files ([DATA_LICENCES.md](../DATA_LICENCES.md)). Hidden tasks never run on your machine, so they never appear in your logs. Do not upload `tasks/`, `raw/`, `arena_work/pred/` or checkpoints to W&B or a shared drive. A W&B project shows your account name: use a team W&B account if you want to stay pseudonymous ([RULES.md § 13](../RULES.md#13-privacy)).

