# Team repository

This repository is your team's entry in the time-series architecture challenge. Our loop trains your model from scratch on every task for a fixed number of epochs and scores its 9 quantiles. The binding rules are the kit's `RULES.md`; the step-by-step guide is the kit's `docs/quickstart.md` (CPU laptop; § 10 for Google Colab).

## What to edit

| File | What you do |
| --- | --- |
| `team.yaml` | **First thing:** your team pseudonym and member ids: paste the lines the team lobby shows. No real names or e-mails. |
| `submission/model.py` | Your model. It already contains a small working model for both regimes; the `TODO` markers show where to start. You may add more `.py` files in `submission/` (relative imports). |
| `submission/design_card.yaml` | Your design choices. Keep it in sync with the code; `validate` warns when they disagree. |
| `ATTRIBUTION.md` | Every piece of code you adapted (MIT, BSD or Apache-2.0 only). |
| `results/` | Written by `tsarena release` only (your self-reported results); never edit it. See the kit's `docs/release.md`. |
| `AGENTS.md`, `CLAUDE.md` | Instructions for coding agents (Claude Code and others). Not uploaded. |
| `docs/architecture.md` | Optional: a page about your model, shown on the leaderboard after review by the course team (Markdown, LaTeX math, `mermaid` and `vega-lite` blocks, PNG/JPEG/WebP figures and CSV/JSON data in `docs/`; no personal data). Delete `docs/` if you do not want a page. |

`tsarena_version` in `team.yaml` is the kit version your code was last checked with; `tsarena update --team team` sets it, so do not edit it by hand. Keep data, built tasks and run outputs **outside** this folder (the quickstart uses the parent folder): `validate` rejects data files anywhere in the repository.

## Before every upload

```bash
python -m tsarena.validate .                                       # rule checks: must end with "validate: OK"
tsarena smoke --code . --tasks ../lookalike --work ../arena_work   # 5 training steps, save, reload, predict
```

A failure here means the VM would most likely reject the submission too.

## Git (optional)

You may keep this folder in git, on any host, as long as the repository is private. The course team never reads it.

## Submit (once per week)

Make a zip of this folder's contents, outside the folder:

```bash
git archive --format zip -o ../submission.zip HEAD          # with git: the last commit
zip -r ../submission.zip . -x '.git/*' 'raw/*' 'tasks/*' 'lookalike/*' 'arena_work/*' '.venv/*' '*__pycache__*'   # without git
```

With your own results attached (official local runs of exactly this code; kit `docs/release.md`):

```bash
tsarena release . --tasks ../tasks --work ../arena_work -o ../submission.zip
```

Then open your team page on the leaderboard, enter the team token from the course team, choose the label `submit` and upload the zip (the receipt time sets the week; one counted submission per week).

- One counted submission per team per week. It counts once the VM's smoke test passes; failed smoke tests are free (at most 5 per team per day). The board accepts at most 10 uploads per team per day.
- The submission time is when the board server receives the zip. Deadline: Sunday 23:59 of that week.
- The team page shows the status (pending → queued → running x/y → complete, failed or rejected) and the feedback. Scores appear on the leaderboard after the weekly run.
- Limits: zip ≤ 5 MB; `submission/` and `team.yaml` ≤ 2 MB; `docs/` ≤ 3 MB.
- Uploaded the wrong zip? Tell the course team on the course forum.
- Never post or commit the team token.

## Nominate your final model

Before the final deadline (on the course page), upload the zip of the code you want scored on the hidden tasks with the label `nominate`. Its code must be identical to one of your counted submissions. Without a nomination, your latest counted submission is the one scored on the hidden tasks.

## Licence

Your code is under the MIT licence in `LICENSE`, with your team as the holder.
