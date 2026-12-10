# Releasing with your own results


The course's evaluator trains every submission on all 16 public tasks, which takes about 4 GPU hours per submission. When many teams submit in the same week, the queue gets long. You can therefore **run the evaluation yourself and upload your results with your code**. Your scores then appear on the leaderboard right away, marked as self-reported, until the evaluator has run your code.

`tsarena release` does the bookkeeping for you. It collects the results of your local runs that belong to exactly the code you are uploading, writes them to `results/results.json`, and builds the upload zip.

The binding rules are in [RULES.md § 5.2](../RULES.md#52-self-reported-results). This page explains how to use the tool.

## What the board does with your results

| Your upload | What the leaderboard shows |
| --- | --- |
| Code only (`tsarena pack`) | Nothing until the evaluator has run it (as before) |
| Code + complete results | Your scores in the **Self-reported** table under the official ranking, marked "unverified", not ranked |
| Code + incomplete results (`--partial`) | Your per-task results on your team page; no overall score until every task is in |
| After the evaluator has run the code | Only the evaluator's scores, in the official ranking. The self-reported ones disappear |

- **Only the evaluator's scores count for the ranking.** Self-reported scores show your progress early; they never replace a run by the course.
- The evaluator still runs every counted submission, in the order received.
- When the evaluator's scores on the same code are clearly worse than your self-reported ones (by more than seed and hardware differences explain), the course team reviews the submission ([RULES.md § 14](../RULES.md#14-fair-play)). Being worse locally than on the course's GPU is normal and never flagged.

## Requirements: what counts as a result

A local run counts for a release only when all of these hold. `tsarena release` checks them for you:

1. **Same code.** The run used exactly the `submission/` and `team.yaml` you are uploading. Any edit after a run makes that run *stale* (comments and whitespace included).
2. **Official budget.** You ran `tsarena run --local` without `--budget`, `--max-epochs` and `--max-steps`, so each task trained with its own epoch cap and time cap ([RULES.md § 6](../RULES.md#6-compute)). Short development runs are kept in your log but are never released.
3. **Current task build.** The tasks were built with the current kit (`tsarena build`). Results on a different build are refused.
4. **Weekly seed.** Seed 0 (the weekly run uses one seed). Other seeds are fine for your own tests and are left out.
5. **All 16 public tasks** for a complete file. With fewer, use `--partial`.

The budget is an epoch cap, so a run that stops with `epochs` or `early_stop` trains as much on your machine as on the course's GPU. A run that stops with `budget` hit the time cap and trained fewer epochs than allowed, so its scores can differ from the evaluator's. The `stop` field of each result line shows the reason, and the device is recorded with every result.

## Step by step

From inside your team repository (folder layout as in [quickstart.md § 0](quickstart.md#0-folder-layout)):

```bash
cd team
python -m tsarena.validate .
tsarena run --local --code . --tasks ../tasks --work ../arena_work --device cuda
tsarena release . --tasks ../tasks --work ../arena_work -o ../submission.zip
```

1. `validate` must end with `validate: OK`.
2. `run --local` trains and scores every public task with its official budget. Its length depends on how fast your model reaches the epoch cap, up to 16 × 60 min of training. It logs each finished task in `../arena_work/results/ledger.jsonl`, so an interrupted run keeps what it finished. Use `--device cpu` without a GPU (slower; tasks that hit the time cap train fewer epochs and score lower).
3. `release` prints how many results it found for the current code, writes `results/results.json` and `results/RESULTS.md`, and builds `../submission.zip`. Upload that zip on your team page as usual ([quickstart.md § 7](quickstart.md#7-submit)).

Open `results/RESULTS.md` to see the table that went into the zip.

### Splitting the work

You do not need to run all tasks in one go:

```bash
tsarena run --local --code . --tasks ../tasks/ltsf_etth1_96_96 --work ../arena_work --device cuda
tsarena release . --tasks ../tasks --work ../arena_work --run-missing --device cuda -o ../submission.zip
```

- Pass a single task folder to `--tasks` to run only that task.
- `release --run-missing` runs the tasks that are still missing (official budget), then releases.
- On several machines (e.g. two Colab sessions): give each its own work folder, copy the ledgers back, and combine them with `--work` repeated:

```bash
tsarena release . --tasks ../tasks --work ../arena_work --work ../colab_work -o ../submission.zip
```

Copy the whole `results/ledger.jsonl` file of each work folder, and do not edit it.

### Uploading partial results

```bash
tsarena release . --tasks ../tasks --work ../arena_work --partial -o ../submission.zip
```

The board shows your per-task results on your team page, but no overall score. Code only, as before: `tsarena pack . -o ../submission.zip`. `pack` includes `results/` only when it matches the code exactly, and leaves stale results out with a note.

## The results file

`results/results.json` is written by `tsarena release` only. Never edit it by hand, and never write it yourself. It holds:

| Field | Meaning |
| --- | --- |
| `format` | `tsarena-results/1` |
| `code_hash` | Hash of `submission/` and `team.yaml`. The board recomputes it from your zip and ignores the results if it differs |
| `seeds`, `tasks`, `complete`, `summary` | What was expected and what is in the file |
| `environment` | Python, torch, kit version, platform, GPU name |
| `cells` | One entry per (task, seed): `status` (ok/failed), `test_wql`, `test_mse`, `val_wql`, `crossing_share`, `steps`, `train_s`, `budget_s`, `params`, `device`, `task_fingerprint`, `finished_at`, `pred_sha256` (hash of the prediction file), `attempts`, `error` |

- **The latest run of each task counts, not the best.** Running a task again with the same code replaces the earlier result. `attempts` shows how many official runs of that code exist for the task. Re-running to pick a lucky result is against the rules ([RULES.md § 5.2](../RULES.md#52-self-reported-results)).
- A failed task (crash, time cap exceeded) is reported as failed. The board scores it like the evaluator does: 2 × the constant forecast.
- Keep your `arena_work/results/ledger.jsonl` files and prediction files until the end of the course. The course team may ask for them.

## Troubleshooting

| Message | What it means | What to do |
| --- | --- | --- |
| `N missing` and `not released: results are incomplete` | Some (task, seed) cells have no usable run | Run them (`--run-missing`, or `run --local` on those task folders), or release with `--partial` |
| `not used, run with older code` | You changed the code after those runs | Run those tasks again. Undoing the edit exactly also works |
| `not used, development budget` | Those runs used `--budget`, `--max-epochs` or `--max-steps` | Run them again without these options |
| `not used, task built differently` | Your tasks come from an older kit build | `tsarena build --out ../tasks`, then run again |
| `warning: ... no ledger` | Wrong `--work` folder, or no run yet | Point `--work` at the folder you used with `run --local` |
| `unreadable line` | A run was killed while writing | Harmless: that line is ignored, run the task again |
| `results/results.json left out` (from `pack`) | The results do not match the current code | Use `tsarena release` |
| `results/...: only results/results.json and results/RESULTS.md belong in results/` | Other files in `results/` | Remove them; keep your notes elsewhere |
| On the board: "results ignored: code_hash does not match" | The zip's code differs from the code the results were made with | Make the zip with `tsarena release` only, never by hand |

## Using a coding agent

Your team repository contains `AGENTS.md` (read by most coding agents) and `CLAUDE.md` (Claude Code). They tell the agent how to run, release and fix problems without breaking the rules. Agents follow the rules above too. In particular, an agent must never edit `results/results.json` or the ledger. Read what the agent did before you upload: the upload is your responsibility.
