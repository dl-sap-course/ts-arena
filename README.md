# ts-arena

*Working name. Version 1.0.*

The kit for the course's time-series architecture challenge. Each team designs one model for regular and irregular time series. Our loop trains it from scratch on each task for a fixed number of epochs. It scores the model's 9 quantiles against the best baseline and the constant forecast.

## Start here

Read and run these in order:

| Step | Document | What you get from it |
| --- | --- | --- |
| 1 | [RULES.md](RULES.md), box "The essentials" and "Words used in these rules" | the challenge in seven points and the terms used everywhere |
| 2 | the **team lobby** (link on the course page in Google Classroom) | your team, each member's member id, the `team.yaml` lines, your team token and the leaderboard link |
| 3 | [docs/quickstart.md](docs/quickstart.md) | from the kit zip to a first uploaded submission, on a laptop CPU (§ 10: Google Colab) |
| 4 | [docs/api.md](docs/api.md) | the functions you write, `TaskSpec`, batches, allowed imports, design card |
| 5 | [docs/cookbook.md](docs/cookbook.md), [docs/blocks.md](docs/blocks.md) | recipes for models and training, the kit's ready-made components, and (§ 12) how to run, track and compare experiments as a team |

Keep for later:

| Document | When |
| --- | --- |
| [RULES.md](RULES.md) (all of it) | before your first counted submission; it is binding |
| [docs/release.md](docs/release.md) | to run the evaluation yourself and upload your results with `tsarena release` |
| [docs/faq.md](docs/faq.md) | short answers to common questions; § Setup problems for an error message you do not understand |
| [CHANGELOG.md](CHANGELOG.md) | what changed in a new kit version |

### Limits at a glance

The numbers are binding in RULES.md; the links go to the section that defines each one.

| Limit | Value |
| --- | --- |
| What runs | One model and recipe, trained from scratch on every task separately; your code sees a `TaskSpec`, never a dataset name ([§ 1](RULES.md#1-what-you-build)) |
| Output | 9 quantiles per query, regular and irregular tasks ([api.md](docs/api.md)) |
| Ranking | 70 % hidden tasks, 30 % public ([§ 2](RULES.md#2-tasks-and-scoring)) |
| Training budget per task | `task.max_epochs` epochs, with a time cap `task.train_budget_s`; prediction has its own time cap ([§ 6](RULES.md#6-compute)) |
| Model size and memory | at most 25 M parameters; the reference GPU's memory ([§ 6](RULES.md#6-compute)) |
| Code | allowed imports only, no file or network access, no pretrained weights or external data, deterministic, all state in `state_dict` ([§ 4](RULES.md#4-forbidden), [§ 7](RULES.md#7-checks)) |
| Upload | code and `team.yaml` ≤ 2 MB, whole zip ≤ 5 MB, no data files ([§ 5](RULES.md#5-submission-quota-and-nomination)) |
| Quota | Open now: label `submit`, 1 counted submission per week (Mon–Sun); failed smoke tests free up to 5 per day; at most 10 uploads per day ([§ 5](RULES.md#5-submission-quota-and-nomination)) |
| Data | keep datasets local; never share ETT files or files derived from them ([DATA_LICENCES.md](DATA_LICENCES.md)) |

The kit is at https://github.com/dl-sap-course/ts-arena (also as a zip on the leaderboard's **Student kit** page, tab Download, with the rules and FAQ). How the course is assessed is on the course page.

## Contents

| Path | What |
| --- | --- |
| `src/tsarena/api.py` | `TaskSpec`, `ObsBatch`, `GridBatch`, `QUANTILE_LEVELS` |
| `src/tsarena/tasks/` | public task builders and the data fetcher |
| `src/tsarena/views.py`, `loop.py`, `run.py`, `cli.py` | batching, training loop, entry points |
| `src/tsarena/score.py` | WQL, ratios, R, I, C, final score |
| `src/tsarena/validate.py`, `design_card.py` | the public rule checks and the design card schema |
| `src/tsarena/track.py`, `sweep.py` | local experiment tracking (`run --local`, `compare`, `plot`) and the validation sweep |
| `starters/` | constant, DLinear, PatchTST and an mTAN-style set model |
| `template/` | the team repository template (copied by each team; includes an example `docs/architecture.md`) |
| `.github/workflows/ci.yml` | kit tests on CPU |
| `schemas/` | hidden-task schemas (shapes only) |

## Submitting

Teams upload a zip of their repository on their **My team** page of the leaderboard. A GPU evaluator runs new uploads and writes status, feedback and scores back to the board. How to do it: [docs/quickstart.md § 7](docs/quickstart.md#7-submit). Rules: [RULES.md § 5](RULES.md#5-submission-quota-and-nomination).

## Install

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu     # CPU build first
git clone https://github.com/dl-sap-course/ts-arena kit
pip install -e "kit[dev]"
```

Without git: download `ts-arena-<version>.zip` from the leaderboard's **Student kit** page, then `unzip ts-arena-<version>.zip && mv ts-arena-<version> kit`.

Update with `tsarena update` (git clone) or `tsarena update ts-arena-<version>.zip` (zip): [docs/quickstart.md § Update the kit](docs/quickstart.md#update-the-kit). Each release is one commit with a tag `vX.Y.Z`; `CHANGELOG.md` lists the changes. Keep your team's code in its own repository, never in the kit folder.

## Commands

```bash
python -m tsarena.validate <repo>          # static and runtime rule checks
python -m tsarena.cli fetch | build | smoke | run | score ...
tsarena run --local --name base --note "..."   # every local run is tracked (docs/cookbook.md § 12)
tsarena compare --work arena_work          # mean ± std per run and task, as a Markdown table
python -m pytest -q                        # kit tests (CPU)
```

## Licence

The kit's code is under the MIT licence (`LICENSE`). Public datasets keep their own licences (see `DATA_LICENCES.md`). The kit downloads the originals and never redistributes them.
