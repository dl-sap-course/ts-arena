# Quickstart

*Version 1.0. Tested end to end on a CPU laptop (Linux, Python 3.12, torch CPU build) in a fresh virtual environment. Google Colab: [§ 10](#10-google-colab). Problems: [faq.md, Setup problems](faq.md#setup-problems).*

This page takes you from the kit to a first uploaded submission. Next, read [api.md](api.md) (the functions you write), then [cookbook.md](cookbook.md) (recipes).

You clone the kit from https://github.com/dl-sap-course/ts-arena (or download it as a zip from the leaderboard's **Student kit** page). The course page gives the leaderboard's address, and you are invited by e-mail. Every command runs on a CPU; a GPU only makes local runs faster.

## 0. Folder layout

Keep everything in one working folder, with your team repository as a subfolder. Data, built tasks and run outputs must stay **outside** the team repository, because `tsarena validate` rejects data files anywhere in it.

```
arena/
  .venv/        Python environment
  kit/          the kit repository (rules, docs, starters, hidden-task schemas)
  raw/          downloaded public originals
  tasks/        built public tasks
  lookalike/    synthetic look-alikes of the hidden tasks
  arena_work/   checkpoints, predictions, local results
  team/         your team repository (the only thing you upload)
```

## 1. Install the kit (5 minutes)

```bash
mkdir arena && cd arena
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
git clone https://github.com/dl-sap-course/ts-arena kit      # or: unzip ts-arena-<version>.zip && mv ts-arena-<version> kit
pip install -e kit
tsarena --help
```

- The CPU build of torch is about 200 MB. Without the `--index-url` line, pip downloads the CUDA build (several GB).
- Python 3.11 or 3.12. On Windows, use WSL 2.
- With an NVIDIA GPU, install the CUDA build of torch (pytorch.org) and add `--device cuda` to `smoke` and `run`.
- A new kit version is announced on the leaderboard. To install it, see [§ Update the kit](#update-the-kit).

## 2. Get your team repository

First form your team in the **team lobby** (link on the course page in Google Classroom). Once you are in a team, the lobby shows each member's **member id**, the ready-made `team.yaml` lines, and, as soon as the course team has issued it, your **team token** and a button to open the leaderboard. Keep the token secret: anyone with it can submit as your team. Team changes close on the date announced on the course page ([RULES § 8](../RULES.md#8-teams)).

Your team repository starts as a copy of the kit's template:

```bash
cp -r kit/template team
cd team && git init && git add -A && git commit -m "template" && cd ..
```

- `git init` is optional. Use git on any host, as long as the repository stays private (no code sharing between teams, [RULES § 4](../RULES.md#4-forbidden)). The course team never reads it; it sees only what you upload.
- Without git: copy the folder, or unpack the template zip from the course page into `team/`.
- The course team sees only the zips you upload, their receipt times and the run results. The VM runs only `submission/` and `team.yaml`; `docs/` is reviewed by the course team and never given to the sandbox.

Edit `team/team.yaml` now: paste the lines the lobby shows (your team's pseudonym and member ids).

## 3. Get the public tasks

`fetch` downloads the original files from their publishers and checks their sha256. `build` turns them into tasks. Start with one regular and one irregular task:

```bash
tsarena fetch ett ushcn --raw raw
tsarena build ltsf_etth1_96_96 p3_ushcn --raw raw --out tasks
```

- All public tasks: run `tsarena fetch --raw raw` (every source), then `tsarena build --raw raw --out tasks`. The 16 tasks are the 12 regular `ltsf_<dataset>_<lookback>_<horizon>` tasks (datasets `etth1`, `ettm1`, `weather`; lookback 96 or 336; horizon 96 or 720), the irregular `p3_physionet2012`, `p3_ushcn` and `p3_activity`, and `bridge_etth2`. The sources are `ett`, `weather`, `ushcn`, `physionet2012` and `human_activity`.
- Already have the original files? `tsarena fetch ett --raw raw --from-dir <folder>` links them instead of downloading them, after the same sha256 check.

## 4. Build the hidden-task look-alikes

For each hidden task, the kit publishes a schema (shape bands only) in `kit/schemas/`. The look-alikes are synthetic tasks with those shapes. Your model must run on them.

```bash
python - kit/schemas lookalike <<'PY'
import pathlib, sys
from tsarena.lookalike import make_lookalike
for p in sorted(pathlib.Path(sys.argv[1]).glob("*.yaml")):
    print(make_lookalike(p, sys.argv[2], p.stem, seed=0, max_windows=200))
PY
```

## 5. Check, smoke, run, score

From inside your team repository:

```bash
cd team
python -m tsarena.validate .
tsarena smoke --code . --tasks ../tasks --work ../arena_work
tsarena smoke --code . --tasks ../lookalike --work ../arena_work
tsarena run --local --code . --tasks ../tasks --work ../arena_work --seeds 0 --budget 15
tsarena score --tasks ../tasks --pred ../arena_work
```

What to expect (template model, laptop CPU):

| Command | Time | Output |
| --- | --- | --- |
| `validate` | 5 s | `validate: OK`, and no `WARNING` line once `team.yaml` is filled in |
| `smoke` (2 public tasks; 5 look-alikes) | 15 s each | one `ok, 5 steps, <params> params, val WQL ...` line per task |
| `run --local --budget 15` | 25 s | one JSON line per task and seed with `val_wql` and `test_wql`; writes `arena_work/local_run.json` |
| `score` | 2 s | test WQL per task and seed (lower is better) |

- `--budget <seconds>` replaces the task's time cap (60 min on the VM). On a laptop, develop with 15–120 s and one or two tasks.
- `--max-epochs N` replaces the task's epoch cap. Without these options a run trains up to the official epoch cap ([RULES.md § 6](../RULES.md#6-compute)); the `stop` field of each result line says which cap ended it.
- `--max-steps N` replays the step count of a VM run (shown in your public-task logs).
- `--seeds 0 1` runs several seeds. The weekly VM runs use 1 seed; the final run uses 3.
- The leaderboard's scores are ratios to baseline rows that the course team runs, so you cannot compute them locally. Locally, compare test WQL with your earlier runs and with the `constant` starter.
- Every `run --local` is recorded: curves in `arena_work/runs/<run>/`, one line per task and seed in `arena_work/runs/index.jsonl`. Name runs with `--name` and say what they test with `--note`; `tsarena compare --work ../arena_work` shows them side by side. How to run ablations as a team: [cookbook.md § 12](cookbook.md#12-experiments-tracking-and-teamwork).

## 6. Start from a starter (optional)

The template already works on both regimes. To start from a starter instead, copy its `submission/` folder over yours. Never copy its `team.yaml`.

```bash
rm -rf submission && cp -r ../kit/starters/dlinear/submission submission
python -m tsarena.validate .
```

The starters are `constant`, `dlinear`, `patchtst` and `mtan`.

## 7. Submit

Check the repository, then package it as a zip **outside** the repository folder.

With git (this packs the last commit; ignored files such as data are left out):

```bash
cd team
python -m tsarena.validate .
tsarena smoke --code . --tasks ../lookalike --work ../arena_work
git add -A && git commit -m "week 2: dlinear baseline"
git archive --format zip -o ../submission.zip HEAD
```

Without git (run it from inside `team/`; it leaves out data folders, caches and git metadata):

```bash
zip -r ../submission.zip . -x '.git/*' 'raw/*' 'tasks/*' 'lookalike/*' 'arena_work/*' '.venv/*' '*__pycache__*' '*.ipynb'
```

Then upload:

1. Open the leaderboard (the lobby's **Open the board** button), go to the **My team** page and enter your team token (the lobby's **Copy token** button).
2. On the **Submit** tab, pick `submission.zip`, check the file count and size the page shows, and press **Upload**. The receipt time sets the week.
3. Follow the status on the **My submissions** tab: pending → queued → running → done, failed or rejected. The reason and, after the run, your feedback appear there too.
4. The **Results** tab lists all your scored submissions, marks the one on the leaderboard (your best public score) and charts your progress.

- What the zip may hold, size limits, the weekly quota and the final candidate: [RULES.md § 5](../RULES.md#5-submission-and-quota).
- Results appear on the leaderboard once your public runs finish, with truncated logs for the public tasks. The hidden runs follow; your feedback then adds their counts and a coarse score ([RULES.md § 11](../RULES.md#11-hidden-tasks)).
- Long evaluator queue? Run the public tasks yourself and attach the results with `tsarena release`. They show on the board as self-reported until the evaluator has run your code ([release.md](release.md)).
- Final model: nothing to do. Your counted submission with the best weekly score is re-run for the final ranking; the team page marks it.
- Architecture page (optional): edit `docs/architecture.md` ([api.md](api.md#architecture-page)). It is shown after review by the course team.

## 8. Keep the design card in sync

Every time you change the model, update `submission/design_card.yaml` ([api.md](api.md#design-card)). `params_declared` is the largest parameter count over the task shapes. `validate` warns, with the measured count, when the two differ by more than a factor 1.25.

---

## 9. Packaging and uploading with `tsarena pack`

The package contains the hidden-task schemas, the starters and the template. These commands therefore work after a pip or git-URL install, without a copy of the kit folder:

```bash
tsarena new team --from dlinear
tsarena lookalike --all --out lookalike --seed 0
cd team
tsarena pack . -o ../submission.zip
```

- `tsarena new DIR --from template|constant|dlinear|patchtst|mtan` creates a team repository. `template` (the default) keeps the example `docs/architecture.md`. A starter replaces `submission/` and leaves `docs/` out. Fill in `team.yaml` before validating.
- `tsarena lookalike --schema hidden_a1 hidden_c2 --out DIR` (or `--all`) builds the look-alike dev sets of § 4 from the packaged schemas. `--max-windows` (default 200) caps their size.
- `tsarena pack DIR -o FILE.zip` runs `validate` first and refuses to pack on any error. The zip holds only `submission/`, `team.yaml` and `docs/`. Caches, data folders and hidden files are left out. Write the zip outside the repository.
- `tsarena release . --tasks ../tasks --work ../arena_work -o ../submission.zip` does the same as `pack`. It also attaches the results of your official local runs of exactly this code ([release.md](release.md)). `pack` leaves out `results/` when it does not match the code.
- `pack` prints the zip's size and sha256. Upload that file on the My team page as in § 7. The board's receipt shows the same sha256.

## 10. Google Colab

The same steps as above, as notebook cells. Colab already has torch; the kit uses it. A free CPU runtime is enough for `validate` and `smoke`; a GPU runtime (Runtime → Change runtime type) makes local runs faster.

Colab files disappear when the runtime stops. Keep your code elsewhere: in your own private git repository (any host), or download the zip you make in cell 6 and keep it.

**Cell 1: kit**

```
!git clone --quiet https://github.com/dl-sap-course/ts-arena /content/kit
!pip install --quiet -e /content/kit
!tsarena --help
```

After `pip install -e`, Colab may ask to restart the session; restart once, then continue with cell 2.

**Cell 2: team folder** (pick one)

```
# a fresh copy of the template
!cp -r /content/kit/template /content/team
# or your own private git repository (use a read token; never save it in the notebook)
# from getpass import getpass
# token = getpass("git token: ")
# !git clone --quiet https://{token}@your-git-host/your-team-repository /content/team
# or a zip you made earlier: upload it in the file browser, then
# !mkdir -p /content/team && unzip -q /content/submission.zip -d /content/team
```

**Cell 3: public tasks and look-alikes**

```
%cd /content
!tsarena fetch ett ushcn --raw raw
!tsarena build ltsf_etth1_96_96 p3_ushcn --raw raw --out tasks
import pathlib
from tsarena.lookalike import make_lookalike
for p in sorted(pathlib.Path("/content/kit/schemas").glob("*.yaml")):
    print(make_lookalike(p, "/content/lookalike", p.stem, seed=0, max_windows=200))
```

**Cell 4: check and smoke**

```
%cd /content/team
!python -m tsarena.validate .
!tsarena smoke --code . --tasks ../tasks --work ../arena_work
!tsarena smoke --code . --tasks ../lookalike --work ../arena_work
```

**Cell 5: short local run and score** (add `--device cuda` on a GPU runtime)

```
!tsarena run --local --code . --tasks ../tasks --work ../arena_work --seeds 0 --budget 60
!tsarena score --tasks ../tasks --pred ../arena_work
```

**Cell 6: edit, package, submit**

Edit `/content/team/submission/model.py` in the file browser (left bar), check it with cell 4, then:

```
%cd /content/team
!rm -f /content/submission.zip
!zip -qr /content/submission.zip . -x '.git/*' '*__pycache__*' '*.ipynb'
from google.colab import files
files.download("/content/submission.zip")
```

Open your team page on the leaderboard, enter your team token and upload `submission.zip` on the Submit tab ([§ 7](#7-submit)). The status and feedback appear on the same page.

- Never put the team token in the notebook.
- If you use git, set a pseudonym and a non-identifying e-mail (`git config user.name`, `user.email`) if you want your commits to stay pseudonymous ([RULES.md § 13](../RULES.md#13-privacy)).
- Never create `.ipynb` files inside `/content/team`: `validate` rejects notebooks in the repository.

## Update the kit

New versions are announced at the top of the leaderboard, and `tsarena` prints a one-line notice (at most once a day) when a git clone is behind. Check which version you have with `tsarena --version`.

Run these from your working folder (`arena/`, [§ 0](#0-folder-layout)). Only `kit/` changes; `team/`, `tasks/`, `raw/`, `lookalike/` and `arena_work/` stay as they are.

```bash
tsarena update --team team --tasks tasks                             # kit cloned with git
tsarena update ts-arena-<version>.zip --team team --tasks tasks      # kit unpacked from a zip
```

By hand, if you prefer:

```bash
# git clone
git -C kit pull --ff-only
pip install -e kit
tsarena validate --code team

# zip: replace only kit/
mv kit kit.old
unzip ts-arena-<version>.zip && mv ts-arena-<version> kit
pip install -e kit
tsarena validate --code team
```

By hand, also set `tsarena_version` in `team/team.yaml` when the first two numbers change (e.g. `"1.1.*"`), and rebuild the tasks if the changelog says so.

- Your team folder is never touched.
- git clone: it fetches the release tags and fast-forwards `kit/` to the newest one. It refuses while you have edits to kit files; undo them (`git -C kit stash`) first.
- zip: the old kit is kept as `kit.<old version>.bak`.
- With `--team`, it sets `tsarena_version` in your `team.yaml` to the new kit version (e.g. `"1.0.*"`); commit that change. `tsarena validate` warns when the line does not match the installed kit.
- If you changed files inside `kit/` (e.g. a starter), the command lists them. Copy what you need from the backup into your team folder. Better: never edit `kit/`; copy what you want to change into `team/`.
- It reinstalls the kit and checks your team code with the new version (`tsarena validate`). It lists the built tasks that changed; rebuild them with the `tsarena build` command it prints.
- It prints the changes since your version. Entries marked **Action needed** require a change in your code; all others do not.
- Compatibility: updates within the same major version keep the documented interface working ([api.md](api.md), `tsarena.blocks`, the hooks). The evaluator always runs the current kit version, so update when a new one is announced.

