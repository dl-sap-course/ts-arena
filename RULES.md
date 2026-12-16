# Challenge rules

*Version 1.0. Changes are announced on the course platform and listed in [§ 15](#15-changelog).*

These rules apply to every team. If another document disagrees with this one, this one wins. Ask questions on the course forum or at office hours.

> **Summary**
>
> 1. You design one model and its training recipe. We train it from scratch on each task separately, for a fixed number of epochs.
> 2. Tasks are regular and irregular time series of different lengths. Your code sees a task description (`TaskSpec`) without the dataset's name.
> 3. The model outputs 9 quantiles per query. Your score compares your quantile loss with the best baseline's; regular and irregular tasks weigh the same.
> 4. 70 % of the final score comes from hidden tasks, which differ from the public ones.
> 5. One counted submission per week, uploaded on your **My team** page. Check it first with `tsarena validate` and `tsarena smoke`.
> 6. No pretrained weights, no external data, no language or foundation models, no code sharing between teams.
> 7. Try your own ideas and test them carefully on both regular and irregular tasks.

| Term | Meaning |
| --- | --- |
| Task | One dataset with one lookback (history length) and one horizon (forecast length), with fixed train / validation / test splits |
| Regular / irregular | Regular series are sampled on a fixed grid. Irregular series have observations at arbitrary times, per channel |
| Bridge task | A regular dataset made irregular by removing observations. It counts in both regimes |
| WQL | The quantile loss used for scoring (§ 2). It differs from GIFT-Eval's WQL |
| Best baseline | The best published model on a task, retrained by us under the same budget. Your score is relative to it |
| Epoch | One pass over a task's training windows, counted in windows seen (§ 6) |
| Constant forecast | Repeats the last value, with a spread taken from the context. A second reference on the board |
| Course model | The course team's own entry, trained under the same budget. It does not affect your score |
| Schema | The published shapes of a hidden task (channels, lengths, missing rate), without its name or data |

## 1. What you build

- One architecture for regular and irregular series. Our training loop trains it from scratch on each task, using only that task's training split, for at most `task.max_epochs` epochs ([§ 6](#6-compute)). Then it predicts the test windows. No model is trained across tasks.
- You submit code: `config(task)`, `build_model(cfg, task)`, optional hooks (`loss`, `configure_optimizers`, `synthetic_batches`, `augment`, `train_step`) and a design card. You may use the kit's components in `tsarena.blocks`. Interface: [docs/api.md](docs/api.md). Examples: [docs/cookbook.md](docs/cookbook.md).
- `config(task)` receives only the `TaskSpec`: regime, channel count, context length, horizon, quantile levels, input views, size limits and budgets. It never receives the dataset's name and must not try to work it out ([§ 4](#4-forbidden)).
- The output is 9 quantiles (levels 0.1, 0.2, …, 0.9) for every query. A point model repeats its value for every level.

## 2. Tasks and scoring

### Tasks

| Set | Regime | Tasks | What you get |
| --- | --- | --- | --- |
| Public | irregular | PhysioNet 2012, USHCN, Human Activity | train, val, test |
| Public | regular | ETTh1, ETTm1, Weather; lookback 96 or 336 × horizon 96 or 720 (12 tasks) | train, val, test |
| Public | bridge | ETTh2 made irregular with our samplers (seed published) | train, val, test |
| Hidden | irregular | clinical datasets, also with splits different from the public protocols | schema, synthetic dev set |
| Hidden | regular | other public datasets, at other lookback × horizon combinations | schema, synthetic dev set |
| Hidden | bridge | a hidden regular dataset made irregular with an unpublished seed | schema, synthetic dev set |

- Bridge tasks have `regime = "irregular"`; your code cannot tell them from other irregular tasks.
- Lookback and horizon change from task to task. Read them from the `TaskSpec`.
- Long horizons use fewer test windows, spaced further apart.
- Each hidden task has a schema and a synthetic dev set with the same shapes. A crash on a hidden task counts as a failed task, so run `tsarena smoke` on the dev sets.
- Values arrive z-scored per channel with the training split's mean and standard deviation. Times are relative to the forecast origin.

### Score

For a target $y$ and your quantiles $\hat y_\tau$, both in z-units:

$$
\mathrm{WQL} = \frac{2}{9} \sum_{\tau \in \{0.1, \dots, 0.9\}} \rho_\tau(y - \hat y_\tau),
\qquad \rho_\tau(d) = \max\big(\tau d,\ (\tau - 1) d\big)
$$

It is averaged over the targets of a window, then over windows and seeds, giving $\mathrm{WQL}_k$ for task $k$. Crossed quantiles are sorted before scoring.

Your result on task $k$ is the ratio $s_k = \mathrm{WQL}_k / \mathrm{WQL}_k^{\text{best baseline}}$; below 1 means you beat the best baseline. The baselines are published architectures with a 9-quantile output, trained with the default pinball loss in the same loop and budget as yours.

Ratios are combined with geometric means: first over the tasks of each dataset ($\bar s_d$), then over the $D_R$ regular datasets ($R$) and the $D_I$ irregular datasets ($I$). The bridge dataset counts in both. The ranking score is

$$
R = \Big(\prod_{d \in \text{regular}} \bar s_d\Big)^{1/D_R},
\qquad
I = \Big(\prod_{d \in \text{irregular}} \bar s_d\Big)^{1/D_I},
\qquad
C = \sqrt{R \cdot I}
$$

- The board shows $100\,(1 - C)\,\%$: +5 % means a 5 % lower loss than the best baseline. Lower $C$ is better.
- A failed task (crash, no checkpoint, wrong shapes, non-finite values) gets twice the constant forecast's loss.
- The final ranking uses your final candidate, the counted submission with your best weekly score (§ 5), re-run with 3 seeds (weekly runs use 1):

$$
C_{\text{final}} = C_{\text{hidden}}^{\,0.7} \cdot C_{\text{public}}^{\,0.3}
$$

- The board also shows the MSE of the median, the spread over seeds, parameter counts and prediction time. They are not ranked; efficiency only breaks ties within noise.

### Public test sets

You may use the public test sets locally for anything, including tuning. The hidden tasks are chosen to differ from them, so a model tuned on the public test sets usually does worse on the hidden tasks, which carry 70 % of the score. The final ranking uses your best counted submission (§ 2, § 5); the weekly board is feedback.

## 3. Allowed

- Any architecture built with the packages in the image: torch, numpy, scipy, einops, pandas, scikit-learn, torchdiffeq and the standard library modules listed in [docs/api.md](docs/api.md#allowed-imports).
- Any loss, optimizer, schedule, augmentation and training step, through the hooks.
- Synthetic data generated in code by `synthetic_batches`. Its windows count toward the epoch cap and its generation time toward the time cap (§ 6).
- Either input view (observation set or grid) where the task offers it.
- Reimplementing published methods. Adapting code under a permissive licence (MIT, BSD, Apache-2.0), credited in `ATTRIBUTION.md`.
- Several Python files in `submission/`, imported with relative imports.

## 4. Forbidden

- Pretrained weights of any kind, including weights you trained yourself outside the VM. Every parameter starts from an initialization in `build_model`.
- Language-model or foundation-model backbones, or any component whose values came from one.
- External data. The only real series your code sees is the training split we load. Synthetic data must come from your code, not from stored values.
- Knowledge distillation from a pretrained model (teacher predictions, soft targets, tables made offline).
- Identifying the dataset:
  - `config`, `build_model` and `synthetic_batches` may use `TaskSpec` fields only through arithmetic and thresholds. No exact-value tests (except `n_channels == 1`), no lookup tables keyed by a field, no `match`, no dataset names.
  - No recognizing a dataset from its data (first values, statistics, lengths). Normalizing by the data is fine.
  - Each threshold needs a reason that does not refer to a dataset. Write it in a comment.

  | Allowed | Forbidden |
  | --- | --- |
  | `width = 64 if task.n_channels > 100 else 128` | `if task.n_channels == 21:` |
  | `patch = max(8, int(task.context_length) // 12)` | `{96: 16, 336: 24}[int(task.context_length)]` |
  | `n_layers = 2 + (task.horizon > 336)` | `if task.horizon == 720 and task.n_channels == 7:` |
  | normalizing each window by its own mean and scale | checking the data's first values or mean |
- Hard-coded data: no tables that could encode targets, statistics or weights. Small method constants (a kernel size, three patch lengths) are fine.
- File access, network access, subprocesses, dynamic code (`eval`, `exec`, computed imports) and the `time` module.
- State kept between prediction calls. `forward` must not store inputs or outputs; all model state lives in `state_dict`.
- Sharing code between teams.

## 5. Submission and quota

- **Team token.** Each team gets one token, privately. It opens your My team page. Do not share it; if it leaks, ask for a new one.
- **The zip** contains your team repository, made from the template:

| Part | Content | Limit |
| --- | --- | --- |
| code | `submission/` and `team.yaml` | 2 MB; text files only (`.py .yaml .yml .md .txt .toml`, `LICENSE`) |
| architecture page (optional) | `docs/architecture.md` and its figures ([§ 5.1](#51-architecture-page)) | page 100 KB, each file 1 MB, `docs/` 3 MB |
| results (optional) | `results/`, written by `tsarena release` ([§ 5.2](#52-self-reported-results)) | 512 KB per file |
| also allowed | `ATTRIBUTION.md`, `LICENSE`, `README.md` | |
| whole zip | | 5 MB |

- **Uploading.** Submissions are open now. Upload the zip on the Submit tab of your My team page. The board's receipt time sets the week (Monday 00:00 to Sunday 23:59, Europe/Rome). At most 10 uploads per team per day.
- **Order.** The evaluator starts new uploads within minutes, one job at a time, first come first served: smoke tests first, then the public tasks of every counted submission, then their hidden tasks.
- **Status** shows on the same page: pending, queued, running, then complete, failed or rejected, with the reason and your feedback.
- **Quota.** One counted submission per team per week (Monday to Sunday), no carry-over. A submission counts once it passes the smoke test on the VM. Failed smoke tests are free (at most 5 per day). A crash after a passed smoke test counts. Faults on our side never count.
- **Leaderboard row.** The weekly leaderboard shows your counted submission with the best public score, not necessarily the latest. Your My team page lists all your submissions with their scores and marks the one on the leaderboard.
- **Final candidate.** You don't choose: your counted submission with the best weekly score ($C_{\text{final}}$ from its weekly public and hidden runs) is your final candidate. Your team page marks it, and it can change with every new counted submission until the final deadline (on the course page). Ties go to the later submission.
- **Smoke test.** A short fit on tiny data for every public task and hidden schema, a pass at the largest shapes, a save-and-reload check, and shape and finiteness checks. Run `tsarena validate` and `tsarena smoke` before uploading.
- Your own git repository is optional and can be on any host. We only read uploads.

### 5.1 Architecture page

An optional page about your model, `docs/architecture.md`, shown behind an "Architecture" button on your board row once the course team approves it.

- Markdown with LaTeX math, Mermaid diagrams, Vega-Lite plots and PNG, JPEG or WebP figures. No SVG; raw HTML shows as text. Details: [docs/api.md](docs/api.md#architecture-page).
- Only your model and results. No personal data: names, e-mails, photos of people or member ids ([§ 13](#13-privacy)).
- A rejected page never blocks your code. `docs/` never reaches the sandbox.
- With your agreement, the course team may also write a page about your model. Approved pages are public to all teams. Teams may reuse the ideas on them; the code-sharing ban of § 4 still applies.

### 5.2 Self-reported results

You may run the public tasks yourself and upload the results with your code ([docs/release.md](docs/release.md)).

- Only `tsarena release` may write `results/`. Never edit it by hand or with another tool.
- It uses your `tsarena run --local` runs of exactly the uploaded code, with the official budget, seed 0, on tasks built with the current kit. For each task the latest run counts, even if an earlier one scored better.
- The board shows these results as "self-reported, unverified", unranked, until the evaluator has run the same code. Only the evaluator's scores count.
- Results are ignored if the code hash does not match or a rule is broken; the code is still run. If the evaluator's scores are clearly worse than yours beyond seed and hardware noise, the submission is reviewed ([§ 14](#14-fair-play)). Scoring worse locally than on our GPU is never flagged.
- Keep your `arena_work/results/ledger.jsonl` and prediction files until the end of the course.
- Altered or fabricated results are deliberate deception ([§ 14](#14-fair-play)).

## 6. Compute

| Item | Value |
| --- | --- |
| Training per task (epoch cap) | `task.max_epochs` epochs: 30 on regular tasks, 200 on irregular tasks (bridge tasks included) |
| Training time cap per task | `task.train_budget_s` = 60 min on the reference GPU, a safety stop for slow code |
| Prediction time per task | `task.predict_budget_s` |
| Parameters | at most 25 M, measured at every public and hidden-schema shape |
| GPU memory | the reference GPU's; the smoke test checks the largest shapes |

- The epoch cap is the training budget. An epoch is one pass over the task's training windows, counted in windows seen. Synthetic windows count too. Batch size does not change the amount of training: a larger batch takes fewer steps.
- Your `config()` may choose fewer epochs (`max_epochs`) and its own early-stopping patience. It cannot exceed the cap.
- Training stops at the epoch cap, at the time cap or by early stopping, whichever comes first. The loop then validates once more and keeps the checkpoint with the best validation WQL.
- The epoch cap gives the same amount of training on any machine: a laptop GPU, Colab and the reference GPU train the same number of epochs, as long as the time cap is not reached. A model that reaches the time cap on the reference GPU trains fewer epochs than allowed. `train_stats.json` records why training stopped ([docs/api.md](docs/api.md#training-budget)).
- The time clock starts before `config()` and covers model building, synthetic data, batching, training and validation. Loading the data is not counted. The loop stops before the step that would pass the time cap.
- A task fails if a phase uses more than 1.2 × its time cap, or if the runner kills the process at 1.2 × the time cap + 120 s.

## 7. Checks

- `tsarena validate` runs locally and on the VM. It checks file layout and sizes, binary files, imports, dynamic code and file access, large literals, the `TaskSpec` rules of § 4, `config`'s output, hook signatures, the design card, `team.yaml` and the parameter cap.
- The VM runs further private checks. A finding sends your code to a person for review (§ 14); it does not reject the submission by itself.
- At prediction time, windows arrive in time order, in batches of `val_batch_size`. Then 2 % of them are predicted again in a fresh process, each inside its original batch, after one warm-up call. A difference above 1e-4 (5e-2 with mixed precision) fails the run.
- A window's prediction may depend only on that window's context and the trained model, never on the other windows in its batch. Reviews check this.
- The smoke test trains twice with the same seed; large differences point to unseeded randomness.
- The sandbox has no network, read-only data and no test targets.

## 8. Teams

- 1 to 3 members. Team changes are possible until the date announced on the course page.
- The team name is a pseudonym: 3–32 characters (letters, digits, space, `_`, `-`), no real names, matriculation numbers or offensive words. The course team checks names at intake.
- `team.yaml` lists only the member ids we issue. Only the course team knows who is in which team.

## 9. Generative AI tools

Allowed for code and brainstorming. Say so in one line of `docs/architecture.md` or your notes. Every member must be able to explain every line of the team's code.

## 10. Course assessment

The course page explains how the course is assessed. These rules cover only the challenge.

## 11. Hidden tasks

- Every counted submission also runs the hidden tasks once (1 seed), after all public runs in the queue. Your feedback then shows how many hidden runs ran and failed, and one score per regime (regular, irregular) against the constant forecast, rounded to 2 significant digits. Nothing else: no task names, logs, timings or per-task results. These weekly hidden scores are not on the board; they only decide which submission is your final candidate (§ 5).
- After the public board freezes (date on the course page), each team's final candidate runs all public and hidden tasks again with 3 seeds. That run gives the final ranking.
- Only your aggregate hidden scores ($C$, $R$, $I$, 3 significant digits) leave the VM. No logs, predictions or per-task results.
- Hidden tasks are never named or shown one by one, even after the course.

## 12. Your code and research

- Your code is yours. Keep the template's MIT `LICENSE` with your team as the holder.
- We may ask to use your code, scores and design card in our research. Each member answers separately; if anyone says no, we do not use the team's code. Your answer has no effect on your grade: examiners see the answers only after grades are registered. You can change your mind by e-mail until 6 months after grades are registered.
- If our work builds on your idea, we credit you by name or pseudonym, as you prefer. If you continue the work with us (thesis, internship) and contribute substantially, you are offered co-authorship.

## 13. Privacy

- Runs, scores and design cards are stored under the team pseudonym, never a person's name.
- Only the course team holds the pseudonym-to-member mapping. It is deleted after grade registration and the appeal period; run records of teams without research consent are then deleted or reduced to anonymous aggregates.
- The board shows pseudonyms, scores, design-card fields and approved architecture pages. My team pages need the team token.

## 14. Fair play

When you register, each member agrees to:

- submit only code your team wrote, or permissively licensed code you credit;
- use no pretrained models, external data or knowledge distilled from pretrained models;
- not try to identify the datasets, read files outside the kit's paths, or use the network from submitted code;
- not share code with other teams;
- explain any part of your code if asked.

**Reviews.** A TA looks at flagged submissions within 3 working days. Before the final ranking we review the top teams, every flagged team and a few others at random. Most problems are accidents: you then get 48 hours to upload a version that changes only the flagged lines, at no quota cost.

**Rule breaks.** A run or a final candidate that gained from breaking a rule is removed from the ranking. Deliberate deception (hidden weights, distillation, copied code, a false design card, altered results) goes to the university's misconduct procedure. Two reviewers must agree before either step.

**Appeal.** Write to the course coordinator within 7 days of the decision. You get a written answer within 7 days.

## 15. Changelog

| Date | Change |
| --- | --- |
| Course start | 1.0: first version. |
