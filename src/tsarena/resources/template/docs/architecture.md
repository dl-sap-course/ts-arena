# Model name

*Optional page.* Replace every section below with your own model, or delete this file. An unchanged copy of this
template is rejected. Once the course team approves the page, it appears on the board behind an "Architecture" button
on your row. Rules: Markdown and LaTeX math; diagrams in `mermaid` blocks; plots as `vega-lite` JSON blocks with
inline data or a CSV in `docs/figures/`; figures as PNG, JPEG or WebP in `docs/figures/` (≤ 1 MB each, 3 MB in total).
Raw HTML is shown as text. Keep it about your model: no personal data.

## Idea

Two or three sentences: what the model does and why it should work on regular and irregular series. Example:
context observations $(t_i, c_i, v_i)$ become tokens; $K$ latent tokens read them by cross-attention; each query
$(t, c)$ reads the latents and outputs 9 non-crossing quantiles. The cost is linear in the number of observations.

## Diagram

```mermaid
flowchart LR
  A["Context set (t, channel, value)"] --> B["Tokenizer"]
  B --> C["Backbone"]
  Q["Queries (t, channel)"] --> D["Decoder"]
  C --> D
  D --> E["Quantile head (9 levels)"]
```

## Design choices and why

One row per choice that matters. Give your own ablation for each (the change in score when the choice is
removed or replaced), or say that none was run.

| Choice | Why | Ablation evidence |
| --- | --- | --- |
| Example: monotone quantile head | no crossing quantiles | plain head instead: WQL +3 % on public tasks (3 seeds) |

## Results on public tasks

*Own experiments, not the official scores* (those are on the leaderboard). Say which tasks, seeds and code
version each number comes from.

| Task | Our WQL | Best baseline WQL | Seeds |
| --- | --- | --- | --- |
| Example: ETTh1, 96 → 96 | ... | ... | 3 |

![Validation loss during training](figures/example.png)

## Efficiency

Parameters (millions), prediction time per window, training time per task, and how they change with the number of
observations or channels.

## Limitations

Where the model is weak or untested (tasks, regimes, long horizons, many channels), and what you would try next.
