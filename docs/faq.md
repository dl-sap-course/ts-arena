# FAQ

*Version 1.0. The rules are in [RULES.md](../RULES.md). Error messages: [Setup problems](#setup-problems).*

## Kit

**Where do we get the kit?**  
Clone it: `git clone https://github.com/dl-sap-course/ts-arena kit`. Without git, download the zip from the leaderboard's **Student kit** page.

**How do we update it?**  
`tsarena update --team team` (or `tsarena update ts-arena-<version>.zip --team team` for a zip). Your team folder is not touched, except the `tsarena_version` line of `team.yaml`. The command checks your code against the new version and lists the changes; entries marked **Action needed** need you ([quickstart.md](quickstart.md#update-the-kit)).

**Where does our own code live?**  
In your team folder, made from `template/`, ideally in your own private git repository (any host). Never inside the kit folder.

**We have no GPU.**  
Run short local tests on CPU (`--budget 60`, one or two tasks), use Google Colab ([quickstart.md § 10](quickstart.md#10-google-colab)), and rely on the weekly VM run for full-budget numbers.

## Training budget

**How long is a task trained?**  
At most `task.max_epochs` epochs, with a time cap of `task.train_budget_s` seconds. Training stops at whichever comes first, or earlier by early stopping, and keeps the checkpoint with the best validation loss. Values: [RULES.md § 6](../RULES.md#6-compute). Details: [api.md § Training budget](api.md#training-budget).

**Does my machine change how much the model trains?**  
Not when training stops with `epochs` or `early_stop` (the `stop` field of each result line of `run --local`): the epoch cap gives the same amount of training on any machine. A run that stops with `budget` hit the time cap and trained fewer epochs than allowed. If that happens on the VM's GPU, make the model or its validation faster.

**Does a larger batch train more?**  
No. The cap counts windows, so a larger batch takes fewer steps for the same number of epochs.

**Does synthetic data count toward the budget?**  
Yes. Synthetic windows count toward the epoch cap, and their generation time toward the time cap.

**How many seeds?**  
One per weekly run, so weekly scores are noisy (ties within noise show as ≈). Three for the final ranking.

## Submissions

**How do we submit?**  
`tsarena pack . -o ../submission.zip`, then upload the zip on your My team page with the label `submit` ([quickstart.md § 7](quickstart.md#7-submit)). Submissions are open now; the receipt time sets the week.

**Does a broken upload use our week?**  
Not if it fails the smoke test on the VM (at most 5 such failures per day). A crash after a passed smoke test does count.

**We uploaded twice in one week.**  
The first upload that passes the smoke test counts; later ones that week (Monday to Sunday) are rejected.

**When do we get feedback on the hidden tasks?**  
With every counted submission: after the public runs of all teams in the queue, your feedback shows how many hidden runs ran or failed and a coarse score per regime ([RULES.md § 11](../RULES.md#11-hidden-tasks)).

**We lost our team token, or someone saw it.**  
Ask the course team for a new one. The old one stops working.

**Which submission is scored on the hidden tasks?**  
Your counted submission with the best weekly score (public and hidden combined). The team page marks it as the final candidate; it is re-run with 3 seeds after the board freezes.

## Scores

**What do "+5 %" and "≈" mean on the board?**  
+5 %: a 5 % lower loss than the best baseline, combined over tasks as in [RULES.md § 2](../RULES.md#2-tasks-and-scoring). ≈: tied within seed noise.

**How are the baselines trained?**  
Like your submission: the published architecture with a 9-quantile output, the default pinball loss, the same budget and the same VM. The list, with papers and code, is on the leaderboard's **Baselines** tab.

**What is the "Course model" row?**  
The course team's own model, trained in the same runner under the same budget. It is explained in a lesson.

**My model gives one value per query.**  
Repeat it for all 9 levels. It will usually lose to a model that learns the spread; the default loss trains a quantile head.

**What if my quantiles cross?**  
The scorer sorts them, which never makes the loss worse. A monotone head (`tsarena.blocks`) avoids crossings.

## Hidden tasks

**What do we know about them?**  
Their schemas in `schemas/`: regime and ranges of channels, lengths and missing rate. Never their names, data or per-task results.

**How do we test on them?**  
Build the look-alikes ([quickstart.md § 4](quickstart.md#4-build-the-hidden-task-look-alikes)) and run `tsarena smoke` on them. Their values are synthetic, so use them only to catch crashes and memory problems.

**What if the final model fails on a hidden task?**  
That task gets twice the constant forecast's loss.

## Code

**Can we build a diffusion, flow-matching, Mamba or ODE model?**  
Yes. Any model written in PyTorch fits, within the allowed imports, the parameter limit and the reference GPU (4 GB, fp32). A sampling head must return 9 quantiles and draw its prediction noise from a fixed seed, or the statelessness check fails: [cookbook.md § 13](cookbook.md#13-sampling-heads-diffusion-flow-matching). For Mamba use `tsarena.blocks.Mamba` ([cookbook.md § 14](cookbook.md#14-a-mamba-encoder)): `mamba_ssm` is not allowed because its CUDA kernels do not run on the reference GPU. Neural ODEs can use `torchdiffeq`.

**May we use the public test sets to choose hyperparameters?**  
Yes, locally. It tends to hurt on the hidden tasks, which are 70 % of the score.

**May we branch on `n_channels`?**  
Yes, with thresholds and arithmetic. Exact-value tests are forbidden, except `== 1`. Write the reason for each threshold in a comment.

**May we copy code from GitHub?**  
Only under a permissive licence (MIT, BSD, Apache-2.0), credited in `ATTRIBUTION.md`. Code without a licence, no.

**May we reuse ideas from other teams' architecture pages?**  
Yes, with credit. Sharing code between teams is still forbidden.

**Why did the VM flag our code when `validate` passed?**  
The VM runs extra private checks. A flag only means that a person will review the code.

**Two runs with the same seed differ slightly.**  
GPU kernels are not bit-exact, and the checks allow for it. Large differences mean unseeded randomness: use the `rng` you are given.

**Can we use `time` to stop early, or save files during training?**  
No. The loop handles the budget (`configure_optimizers` receives the progress) and saves the best checkpoint.

**Can `forward` remember earlier windows?**  
No. The runner predicts some windows again in a fresh process and compares.

**Can we write `getattr(nn, "GELU")`?**  
Yes, with a literal name. A computed name is rejected.

**Is `torchvision` available?**  
No. `torch.nn` has most of what you need.

## Setup problems

If nothing here helps, post the command and the last 20 lines of its output on the course forum. Never post your team token.

| Symptom | Fix |
| --- | --- |
| `pip install` downloads several GB | pip picked the CUDA build of torch. Install `torch --index-url https://download.pytorch.org/whl/cpu` first, then the kit. |
| `tsarena: command not found` | Activate the virtual environment, or use `python -m tsarena.cli ...`. |
| `ModuleNotFoundError: tsarena` in Colab | Restart the session once after `pip install -e`. |
| `validate`: `'.npz' files are not allowed` (or `.csv`, `.pt`, ...) | Data or outputs are inside the team repository. Keep `raw/`, `tasks/`, `lookalike/` and `arena_work/` in the parent folder ([quickstart.md § 0](quickstart.md#0-folder-layout)). |
| `validate`: `'members' is empty` | Paste the `team.yaml` lines shown in the team lobby. |
| `validate`: `tsarena_version is ... but this kit is ...` | Run `tsarena update --team team` and commit `team.yaml`. |
| `validate`: `params_declared ... measured ...` | Put the measured count in the design card. |
| `validate`: `import of 'os' is not allowed` | Only the packages in [api.md](api.md#allowed-imports) may be imported. |
| `validate`: `equality test on a value derived from TaskSpec` | Use a threshold (`n_channels > 100`), not an exact value. |
| `smoke`: `STUDENT ERROR: ... shape` | `forward` returns `[B, M, 9]` for an `ObsBatch` and `[B, H, C, 9]` for a `GridBatch` ([api.md](api.md#functions-you-write)). |
| `smoke` fails only on a look-alike, or out of memory | Hidden tasks can be wider or longer. Shrink the batch or the width above a threshold on `n_channels` or `max_obs_per_window`. |
| `fetch`: sha256 mismatch | Delete `raw/<source>/` and fetch again. |
| My team page refuses the token | Copy it again from the lobby; a token is replaced when a member leaves. Otherwise ask the course team. |
| Upload refused: data file, size, or missing `submission/` | Make the zip with `tsarena pack` from the team folder. Large figures in `docs/`: compress them (1 MB each). |
| Status stays `pending` | The evaluator has not started yet. Your receipt time is what counts for the deadline. |
| Status `rejected` | The reason is shown next to it. A rejected upload does not use your week. |
| We uploaded the wrong zip | Tell the course team on the forum; do not upload repeatedly. |
