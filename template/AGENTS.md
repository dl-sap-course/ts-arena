# Instructions for coding agents

This folder is a team's entry in a course challenge on time-series forecasting. The team designs one model in `submission/`. The course trains it from scratch on every task for a fixed number of epochs and scores its 9 quantiles. You help the team. The rules bind you as much as them.

**Binding rules:** the kit's `RULES.md`. **Interface:** `docs/api.md`. **Recipes:** `docs/cookbook.md`. **Releasing with results:** `docs/release.md`. All are in the kit folder (`python -c "import tsarena, pathlib; print(pathlib.Path(tsarena.__file__).parents[2])"` prints where the kit lives). Read the relevant one before acting. Where this file and `RULES.md` disagree, `RULES.md` wins.

## Folder layout (do not change it)

```
team/            this repository: submission/, team.yaml, docs/ (optional page), results/ (written by tsarena release)
../tasks/        built public tasks (tsarena build)       never inside this repository
../lookalike/    hidden-task look-alikes (tsarena lookalike)
../arena_work/   checkpoints, predictions, results/ledger.jsonl (tsarena run --local)
```

Data, task builds, checkpoints and run outputs stay **outside** this repository. `validate` rejects data files in it.

## Never

- Never edit `results/results.json`, `results/RESULTS.md` or any `ledger.jsonl` by hand or with a script. Only `tsarena release` and `tsarena run --local` write them. Altered results are a misconduct case for the team (RULES.md § 5.2, § 14).
- Never run a task again with the same code to get a better result for a release. The latest run counts, and every run is logged.
- Never add pretrained weights, external data, downloads, network access, or code that reads files outside the paths the kit passes in. Never try to identify a dataset from its data (RULES.md § 4).
- Never put names, e-mails or other personal data in any file. `team.yaml` holds a pseudonym and member ids only.
- Never edit `tsarena_version` in `team.yaml` by hand (`tsarena update --team` sets it), and never edit the kit's own files to make a check pass.
- Never post or store the team token in any file.
- Never upload anything yourself. Build the zip, report what is in it, and let the team upload it on their team page.

## Commands (run from inside this folder)

| Goal | Command |
| --- | --- |
| Rule checks | `python -m tsarena.validate .` (must end with `validate: OK`) |
| Quick test on the hidden-task shapes | `tsarena smoke --code . --tasks ../lookalike --work ../arena_work` |
| Development run (short, not releasable) | `tsarena run --local --code . --tasks ../tasks/<task_id> --work ../arena_work --budget 60` |
| Official run, every public task (releasable) | `tsarena run --local --code . --tasks ../tasks --work ../arena_work --device cuda` |
| Release: results + zip | `tsarena release . --tasks ../tasks --work ../arena_work -o ../submission.zip` |
| Release, run what is missing first | `tsarena release . --tasks ../tasks --work ../arena_work --run-missing --device cuda -o ../submission.zip` |
| Release with incomplete results | add `--partial` |
| Code-only zip | `tsarena pack . -o ../submission.zip` |
| Hyper-parameter search (validation split only) | `tsarena sweep --code . --tasks ../tasks --space space.yaml` |
| Named experiment, one change (not releasable) | `tsarena run --local --code . --tasks ../tasks/<regular> ../tasks/<irregular> --work ../arena_work --seeds 0 1 2 --budget 120 --name <name> --note "<what it tests>" --set <key>=<value>` |
| Compare runs (mean ± std over seeds) | `tsarena compare <run> <run> --work ../arena_work --ref <run>` |

An official run trains every task up to its epoch cap, with a time cap of 60 min per task (RULES.md § 6). Its length depends on how fast the model reaches the epoch cap, up to 16 × 60 min of training for all 16 public tasks. Ask the team before you start one, and run it in the background or in a terminal the team controls, not inside a short tool timeout. Development runs with `--budget`, `--max-epochs` or `--max-steps` are for trying ideas. They are logged, but `release` never uses them.

## Preparing a release

1. Make sure the code is final. Any edit to `submission/` or `team.yaml` after the official runs makes them stale, comments and whitespace included.
2. `python -m tsarena.validate .`, then `tsarena smoke --code . --tasks ../lookalike --work ../arena_work`.
3. Official runs for the missing tasks (see the table), or `release --run-missing`.
4. `tsarena release . --tasks ../tasks --work ../arena_work -o ../submission.zip`.
5. Report to the team:
   - the summary line `release` printed;
   - the table in `results/RESULTS.md`;
   - anything listed as missing, stale, development budget or other build;
   - the zip's path and sha256.
   The team uploads the zip on their team page with the label `submit-wNN`.

If the work ran on several machines, combine the ledgers with `--work` repeated (`--work ../arena_work --work ../colab_work`). Copy the ledgers whole.

## When something goes wrong

| Symptom | Cause | Fix |
| --- | --- | --- |
| `release`: `N missing`, exit code 3 | No usable official run for those (task, seed) cells | Run them (`--run-missing`, or `run --local` on those task folders) or, if the team agrees, `--partial` |
| `not used, run with older code` | The code changed after those runs | Run them again with the current code. Do not revert or fake anything to match old runs unless the team wants the old code back |
| `not used, development budget` | Runs used `--budget`, `--max-epochs` or `--max-steps` | Run again without them |
| `not used, task built differently` | Tasks built by an older kit | `tsarena build --out ../tasks`, then run again |
| `validate` errors | A rule is broken | Fix the code, not the check. Explain each error to the team; `RULES.md` § 4 and `docs/api.md` say why |
| `StudentError` in a run | The model crashed (shapes, NaN, device) | Reproduce on one task with `--budget 30`, fix `submission/`, then re-run the official runs |
| `BudgetExceeded` | Training or prediction overran its time cap | Make the model or its validation cheaper (`docs/cookbook.md`); never raise the budget for a release |
| A result line shows `"stop": "budget"` | Training hit the time cap before the epoch cap, so the model trains fewer epochs than allowed | Tell the team; a faster model or cheaper validation trains the full epoch cap (`docs/api.md` § Training budget) |
| CUDA out of memory | Model or batch too large for the GPU | Lower `batch_size` or the model size in `config(task)`; the course GPU (GTX 960) has 4 GB |
| `zip is ... over the 5 MB upload limit` | Large files in `docs/` or `submission/` | Shrink figures; keep data outside the repository |
| The board says "results ignored" | The zip's code differs from the code the results were made with | Build the zip with `tsarena release` only |

If a fix would need a rule exception, stop and tell the team to ask the course team on the forum.

## Before you hand back

- `python -m tsarena.validate .` passes.
- `submission/design_card.yaml` matches the code (`validate` warns when it does not).
- `ATTRIBUTION.md` lists every piece of adapted code (MIT, BSD or Apache-2.0 only).
- Tell the team in plain words what you changed, which runs you started and whether any result is missing or stale.
