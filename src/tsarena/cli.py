"""Local runner: `python -m tsarena.cli {fetch,build,validate,smoke,run,score,lookalike,new,pack,sweep}`.

`run --local` does fit + predict (+ score when tsarena.score is available) for every task dir under
--tasks, for each seed, with an optional local budget override. Same code path as the VM.
`lookalike` builds synthetic dev sets from the packaged hidden-task schemas, `new` starts a team
repository from the packaged template or a starter, `pack` builds the zip that is uploaded on the board,
`release` collects the local results of the current code (tsarena/results.py) and builds the zip with them,
`sweep` searches overrides of config(task) on the validation split (tsarena/sweep.py).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

from . import loop
from . import run as runmod
from .submission import BudgetExceeded, StudentError


def _optional(module: str):
    try:
        return importlib.import_module(module)
    except ImportError as e:
        print(f"{module} is not available in this install ({e}).", file=sys.stderr)
        return None


def task_dirs(path) -> list[Path]:
    """A task dir (has spec.json), or every task dir directly under a root; a list of either, in order."""
    if isinstance(path, list | tuple):
        out = []
        for x in path:
            out += [d for d in task_dirs(x) if d not in out]
        return out
    p = Path(path)
    if (p / "spec.json").exists():
        return [p]
    return sorted(d for d in p.iterdir() if (d / "spec.json").exists())


def _task_id(d: Path) -> str:
    h = d / "handle.json"
    return json.loads(h.read_text()).get("task_id", d.name) if h.exists() else d.name


def cmd_fetch(a) -> int:
    m = _optional("tsarena.tasks.fetch")
    if m is None:
        return 1
    m.fetch(a.names or None, a.raw, from_dir=a.from_dir)  # no names = every public source
    return 0


def cmd_build(a) -> int:
    m = _optional("tsarena.tasks.registry")
    if m is None:
        return 1
    ids = a.task_ids or list(m.PUBLIC_TASKS)
    for t in ids:
        print(m.build(t, a.raw, a.out))
    return 0


def cmd_validate(a) -> int:
    m = _optional("tsarena.validate")
    if m is None:
        return 1
    rep = m.validate_submission(a.code)
    if rep.ok:  # static checks passed: import the code and run the runtime checks (purity, cap, card)
        rt = m.validate_runtime(a.code)
        rep.errors += rt.errors
        rep.warnings += rt.warnings
        rep.ok = rep.ok and rt.ok
    for w in rep.warnings:
        print(f"warning: {w}")
    for e in rep.errors:
        print(f"error: {e}")
    print("OK" if rep.ok else "FAILED")
    return 0 if rep.ok else runmod.EXIT_STUDENT


def cmd_smoke(a) -> int:
    rc = 0
    for d in task_dirs(a.tasks):
        tid = _task_id(d)
        work = Path(a.work) / "smoke" / tid
        try:
            res = runmod.smoke(a.code, d, work / "ckpt", work / "out", a.seed, a.device)
            print(f"{tid}: ok, {res['steps']} steps, {res['params']} params, val WQL {res['best_val_wql']:.4f}")
        except StudentError as e:
            print(f"{tid}: STUDENT ERROR: {e}")
            rc = runmod.EXIT_STUDENT
        except BudgetExceeded as e:
            print(f"{tid}: BUDGET EXCEEDED: {e}")
            rc = rc or runmod.EXIT_BUDGET
    return rc


def _score(d: Path, pred: Path):
    try:
        score = importlib.import_module("tsarena.score")
    except ImportError:
        return None
    if not (d / "test_targets.npz").exists():
        return None
    return score.score_task(d, pred)


def run_cell(d: Path, code, work, seed: int, budget=None, device: str = "cpu", max_steps=None,
             code_hash: str | None = None, overrides: dict | None = None, track: dict | None = None,
             max_epochs=None) -> tuple[dict, int]:
    """fit + predict + score one (task, seed); appends the cell to the ledger (tsarena.results). Returns (row, rc).

    `overrides` (--set) are merged over config(task); such cells never count for a release.
    `track`: dict(run, backends, meta, wandb_project, wandb_entity) for tsarena.track, or None."""
    from . import results as RES

    tid = _task_id(d)
    ck = Path(work) / "ckpt" / tid / f"seed{seed}"
    t = time.monotonic()
    row, rc = {"task_id": tid, "seed": seed}, 0
    tracker = None
    if track and track["backends"]:
        from . import track as TR
        tracker = TR.Tracker(work, track["run"], tid, seed, track["backends"],
                             {**track["meta"], "overrides": overrides or {}, "code_hash": code_hash},
                             track.get("wandb_project"), track.get("wandb_entity"))
    try:
        st = loop.fit(d, code, ck, seed, budget_s=budget, device=device, max_steps=max_steps,
                      cfg_overrides=overrides or None, tracker=tracker, max_epochs=max_epochs)
        pred = loop.predict(d, code, ck, work, seed, device=device)
        row.update(steps=st["steps"], train_s=st["train_s"], budget_s=st["budget_s"], stop=st["stop_reason"],
                   epochs_seen=st.get("epochs_seen"), params=st["params"], val_wql=st["best_val_wql"], pred=str(pred))
        sc = _score(d, pred)
        if sc is not None:
            row.update({f"test_{k}": v for k, v in sc.items()})
    except (StudentError, BudgetExceeded) as e:
        row["error"] = f"{type(e).__name__}: {str(e).splitlines()[0]}"
        rc = runmod.EXIT_STUDENT if isinstance(e, StudentError) else runmod.EXIT_BUDGET
    row["wall_s"] = round(time.monotonic() - t, 2)
    if tracker is not None:
        tracker.finish({k: row.get(k) for k in ("val_wql", "test_wql", "test_mse", "steps", "train_s", "params",
                                                 "stop", "error", "wall_s")})
    if code_hash is not None:
        try:
            now_hash = RES.code_hash(code)
        except OSError:
            now_hash = None
        scored = "test_wql" in row and "error" not in row
        if scored or "error" in row:  # a cell without test targets (no score) is not a result
            RES.append_ledger(work, {
                "task_id": tid, "seed": seed, "status": "ok" if scored else "failed",
                # code edited while this cell ran -> the cell belongs to no code version
                "code_hash": code_hash if now_hash == code_hash else "changed-during-run",
                "task_fingerprint": RES.task_fingerprint(d), "budget_s": row.get("budget_s", budget),
                "budget_override": budget is not None or max_epochs is not None, "max_steps": max_steps,
                "max_epochs_override": max_epochs, "stop": row.get("stop"), "epochs_seen": row.get("epochs_seen"),
                "device": device,
                "overrides": overrides or None, "run": track["run"] if track else None,
                "kit_version": RES.__version__, "finished_at": RES.now_iso(),
                "test_wql": row.get("test_wql"), "test_mse": row.get("test_mse"), "val_wql": row.get("val_wql"),
                "crossing_share": row.get("test_crossing_share"), "n_windows": row.get("test_n_windows"),
                "steps": row.get("steps"), "train_s": row.get("train_s"), "params": row.get("params"),
                "pred_sha256": RES.file_sha256(row["pred"]) if row.get("pred") else None,
                "error": row.get("error")})
    return row, rc


def _code_hash_or_none(code) -> str | None:
    from . import results as RES

    try:
        return RES.code_hash(code) if (Path(code) / "submission").is_dir() else None
    except OSError:
        return None


def cmd_run(a) -> int:
    if not a.local:
        print("only --local is supported here; the evaluator runs uploads on the course GPU", file=sys.stderr)
        return 1
    from . import track as TR

    rows, rc = [], 0
    chash = _code_hash_or_none(a.code)
    try:
        overrides = TR.parse_sets(a.set, a.set_file)
        backends = TR.parse_backends(a.log)
        TR.check_backends(backends)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    run = TR.safe_name(a.name) if a.name else TR.default_name(chash)
    track = {"run": run, "backends": backends, "wandb_project": a.wandb_project, "wandb_entity": a.wandb_entity,
             "meta": {"who": a.who or TR.default_who(a.code), "note": a.note or ""}}
    if backends:
        print(f"run {run!r}: logging to {', '.join(backends)}"
              + ("" if a.name else " (name your runs with --name and say why with --note)"))
    if overrides:
        print(f"overrides {json.dumps(overrides, sort_keys=True)}: an experiment, not counted for a release; "
              "write the values you keep into config(task)")
    for d in task_dirs(a.tasks):
        for seed in a.seeds:
            row, r = run_cell(d, a.code, a.work, seed, a.budget, a.device, a.max_steps, chash, overrides, track,
                              a.max_epochs)
            rc = rc or r
            rows.append(row)
            print(json.dumps(row))
    out = Path(a.work) / "local_run.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    print(f"wrote {out}")
    if backends:
        print(f"curves in {Path(a.work) / 'runs' / run}; compare runs with `tsarena compare --work {a.work}`")
    if chash is not None:
        dev = (" (development run: not usable for a release)"
               if a.budget is not None or a.max_epochs is not None or a.max_steps or overrides else "")
        print(f"cells logged in {Path(a.work) / 'results' / 'ledger.jsonl'}{dev}")
    return rc


def cmd_compare(a) -> int:
    from . import track as TR

    print(TR.compare(TR.read_index(a.work or ["arena_work"]), a.runs or None, a.ref, a.metric, a.last, a.who))
    return 0


def cmd_plot(a) -> int:
    from . import track as TR

    try:
        print(f"wrote {TR.plot(a.work or ['arena_work'], a.runs, a.task, a.out, a.seed)}")
    except (RuntimeError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def cmd_score(a) -> int:
    score = _optional("tsarena.score")
    if score is None:
        return 1
    for d in task_dirs(a.tasks):
        tid = _task_id(d)
        for p in sorted((Path(a.pred) / "pred" / tid).glob("seed*.npz")):
            print(json.dumps({"task_id": tid, "file": p.name, **score.score_task(d, p)}))
    return 0


def cmd_lookalike(a) -> int:
    from . import packaged
    from .lookalike import make_lookalike

    names = packaged.schema_names() if a.all else (a.schema or [])
    if not names:
        print(f"give --schema NAME ... or --all (packaged: {', '.join(packaged.schema_names())})", file=sys.stderr)
        return 2
    for n in names:
        try:
            schema = packaged.load_schema(n)
        except KeyError as e:
            print(e.args[0], file=sys.stderr)
            return 2
        print(make_lookalike(schema, a.out, n, seed=a.seed, max_windows=a.max_windows))
    return 0


def cmd_new(a) -> int:
    from . import packaged

    dst = Path(a.dir)
    if dst.exists() and any(dst.iterdir()):
        print(f"{dst} exists and is not empty; choose a new folder", file=sys.stderr)
        return 2
    starters = packaged.starter_names()
    if a.source != "template" and a.source not in starters:
        print(f"unknown --from {a.source!r} (template, {', '.join(starters)})", file=sys.stderr)
        return 2
    res = packaged.root()
    packaged.copy_tree(res / "template", dst)  # README, LICENSE, ATTRIBUTION, .gitignore, team.yaml placeholder
    if a.source != "template":
        # The starter's model replaces the template's; the template's architecture page describes the
        # template model, so it is not kept (write your own docs/architecture.md if you want one).
        shutil.rmtree(dst / "submission")
        packaged.copy_tree(res / "starters" / a.source / "submission", dst / "submission")
        shutil.rmtree(dst / "docs", ignore_errors=True)
    print(f"created {dst} from {a.source}")
    print("next: edit team.yaml (pseudonym and member ids), then `python -m tsarena.validate " + str(dst) + "`")
    return 0


PACK_ROOTS = ("submission", "team.yaml", "docs")
# Only caches are skipped: everything else under the pack roots was checked by validate and goes in the zip,
# so the evaluator receives exactly what validate accepted. Keep data outside submission/ and docs/.
PACK_SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints"}
MAX_ZIP_BYTES = 5 * 1024 * 1024


def pack_files(code: Path) -> list[Path]:
    """Files that go into the upload zip: submission/, team.yaml and docs/, minus caches, data dirs and dot-files."""
    from .validate import _git_visible

    visible = _git_visible(code)  # same file set as validate (git-ignored files excluded in a git work tree)
    out = []
    for name in PACK_ROOTS:
        p = code / name
        if p.is_file():
            out.append(p)
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                rel = f.relative_to(code).parts
                if not f.is_file() or f.suffix == ".pyc":
                    continue
                if any(part.startswith(".") or part in PACK_SKIP_DIRS for part in rel):
                    continue
                if visible is not None and "/".join(rel) not in visible:
                    continue
                out.append(f)
    return out


def _results_files(code: Path, chash: str) -> tuple[list[Path], str | None]:
    """results/ files that may go into the zip, and a note when they are left out (stale or broken)."""
    from . import results as RES

    rj = code / RES.RESULTS_FILE
    if not rj.exists():
        return [], None
    try:
        obj = json.loads(rj.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        return [], f"{RES.RESULTS_FILE} is unreadable ({e}); left out"
    errs = RES.check_results(obj, code_hash_expected=chash)
    if errs:
        return [], f"{RES.RESULTS_FILE} left out: {errs[0]}"
    files = [rj] + ([code / RES.SUMMARY_FILE] if (code / RES.SUMMARY_FILE).exists() else [])
    return files, None


def _write_zip(code: Path, out: Path, files: list[Path]) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(code).as_posix())
    size = out.stat().st_size
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    if size > MAX_ZIP_BYTES:
        out.unlink()
        print(f"not packed: zip is {size / 1e6:.2f} MB, over the 5 MB upload limit", file=sys.stderr)
        return runmod.EXIT_STUDENT
    print(f"wrote {out}: {len(files)} files, {size / 1e3:.1f} kB")
    print(f"sha256 {sha}")
    print("upload it on your team page; the board's receipt shows the same sha256")
    return 0


def _pack_checks(code: Path, out: Path) -> int:
    rc = cmd_validate(argparse.Namespace(code=str(code)))
    if rc != 0:
        print("not packed: fix the validate errors above first", file=sys.stderr)
        return rc
    if out.resolve().is_relative_to(code.resolve()):
        print(f"{out}: write the zip outside the repository folder", file=sys.stderr)
        return 2
    return 0


def cmd_pack(a) -> int:
    from . import results as RES

    code, out = Path(a.dir), Path(a.output)
    rc = _pack_checks(code, out)
    if rc:
        return rc
    files = pack_files(code)
    extra, note = _results_files(code, RES.code_hash(code))
    if note:
        print(f"note: {note}. Run `tsarena release` to attach up-to-date results.", file=sys.stderr)
    elif extra:
        print(f"including {RES.RESULTS_FILE} (self-reported results for this exact code)")
    return _write_zip(code, out, files + extra)


def cmd_release(a) -> int:
    """validate -> collect ledger cells for this exact code -> (optionally) run what is missing -> write
    results/results.json and results/RESULTS.md -> zip. Never edits results by hand; see docs/release.md."""
    from . import results as RES

    code, out = Path(a.dir), Path(a.output)
    rc = _pack_checks(code, out)
    if rc:
        return rc
    dirs = task_dirs(a.tasks) if Path(a.tasks).exists() else []
    if not dirs:
        print(f"no built tasks under {a.tasks} (build them with `tsarena build --out {a.tasks}`)", file=sys.stderr)
        return 2
    if a.only:
        dirs = [d for d in dirs if _task_id(d) in set(a.only)]
    tasks = {_task_id(d): d for d in dirs}
    missing_public = []
    try:
        from .tasks.registry import PUBLIC_TASKS

        if not a.only:  # --only names its tasks explicitly (the course's intake checks them anyway)
            missing_public = sorted(set(PUBLIC_TASKS) - set(tasks))
            tasks = {t: d for t, d in tasks.items() if t in PUBLIC_TASKS}
    except ImportError:
        pass
    if missing_public:
        print(f"warning: {len(missing_public)} public tasks are not built under {a.tasks}: "
              f"{', '.join(missing_public)}", file=sys.stderr)
    fps = {t: RES.task_fingerprint(d) for t, d in tasks.items()}
    chash = RES.code_hash(code)
    works = a.work or ["arena_work"]
    cells, warns = RES.read_ledgers(works)
    for w in warns:
        print(f"warning: {w}", file=sys.stderr)
    col = RES.collect(cells, chash, fps, a.seeds)
    print(f"code hash {chash[:16]}…: {len(col['chosen'])} usable cells, {len(col['missing'])} missing "
          f"({len(tasks)} tasks x seeds {a.seeds})")
    if col["missing"] and a.run_missing:
        print(f"running {len(col['missing'])} missing cells with the official budget on {a.device} "
              "(each task trains up to its epoch cap, within its time cap)")
        for tid, seed in col["missing"]:
            row, _ = run_cell(tasks[tid], code, works[0], seed, None, a.device, None, chash)
            print(json.dumps({k: row.get(k) for k in ("task_id", "seed", "test_wql", "train_s", "error")}))
        cells, _ = RES.read_ledgers(works)
        col = RES.collect(cells, chash, fps, a.seeds)
    for title, key in (("run with older code", "stale"), ("development budget (--budget/--max-steps)", "dev"),
                       ("task built differently (rebuild the tasks)", "other_build")):
        if col[key]:
            print(f"  not used, {title}: {', '.join(f'{t}/s{s}' for t, s in col[key])}")
    if col["missing"]:
        print("  missing: " + ", ".join(f"{t}/s{s}" for t, s in col["missing"]))
        if not a.partial:
            print("not released: results are incomplete. Run the missing cells (`tsarena release ... --run-missing`, "
                  "or `tsarena run --local` without --budget, also split over machines and combined with several "
                  "--work), or pass --partial to upload what you have (no composite score until complete).",
                  file=sys.stderr)
            return 3
    obj = RES.build_results(col["chosen"], chash, sorted(tasks), a.seeds, RES.environment(a.device))
    errs = RES.check_results(obj, code_hash_expected=chash)
    if errs:
        print("not released: " + "; ".join(errs), file=sys.stderr)
        return 2
    (code / RES.RESULTS_DIR).mkdir(exist_ok=True)
    (code / RES.RESULTS_FILE).write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    (code / RES.SUMMARY_FILE).write_text(RES.summary_markdown(obj, col["missing"], col["stale"], col["dev"],
                                                              col["other_build"]), encoding="utf-8")
    print(f"wrote {code / RES.RESULTS_FILE} and {code / RES.SUMMARY_FILE}")
    files, note = _results_files(code, chash)
    if note:  # cannot happen unless the files changed under us
        print(f"not released: {note}", file=sys.stderr)
        return 2
    return _write_zip(code, out, pack_files(code) + files)


def cmd_sweep(a) -> int:
    from . import sweep

    tds = task_dirs(a.tasks)
    if not tds:
        print(f"no task dirs under {a.tasks}", file=sys.stderr)
        return 1
    sweep.run_sweep(a.code, tds, a.space, a.out, mode=a.mode, n_trials=a.trials, budget_s=a.budget,
                    max_steps=a.max_steps, seeds=a.seeds, device=a.device, keep_checkpoints=a.keep_checkpoints)
    return 0


def cmd_update(a) -> int:
    from .update import UpdateError, git_update, update

    try:
        if a.zip:
            update(a.zip, kit=a.kit, team=a.team, tasks=a.tasks, yes=a.yes, force=a.force, install=not a.no_install)
        else:
            git_update(kit=a.kit, team=a.team, tasks=a.tasks, yes=a.yes, force=a.force, install=not a.no_install)
    except UpdateError as e:
        print(f"update refused: {e}")
        return 1
    if a.team:  # also when the kit was already up to date: the line follows the installed kit
        from .update import installed_kit_dir, kit_version, set_team_version, team_series

        kit = Path(a.kit) if a.kit else installed_kit_dir()
        ver = kit_version(kit) if kit else None
        if ver and set_team_version(Path(a.team), ver):
            print(f"team.yaml: tsarena_version set to {team_series(ver)} (commit this change).")
    return 0


def main(argv=None) -> int:
    from . import __version__

    ap = argparse.ArgumentParser(prog="tsarena")
    ap.add_argument("--version", action="version", version=f"tsarena {__version__}")
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("fetch", help="download the public originals")
    p.add_argument("names", nargs="*")
    p.add_argument("--raw", default="raw")
    p.add_argument("--from-dir", default=None)
    p = sp.add_parser("build", help="materialize public tasks")
    p.add_argument("task_ids", nargs="*")
    p.add_argument("--raw", default="raw")
    p.add_argument("--out", default="tasks")
    p = sp.add_parser("validate", help="static checks and design card")
    p.add_argument("--code", default=".")
    for name in ("smoke", "run"):
        p = sp.add_parser(name)
        p.add_argument("--code", default=".")
        p.add_argument("--tasks", nargs="+", default=["tasks"], help="task dirs or roots of task dirs")
        p.add_argument("--work", default="arena_work")
        p.add_argument("--device", default="cpu")
        if name == "smoke":
            p.add_argument("--seed", type=int, default=0)
        else:
            p.add_argument("--local", action="store_true")
            p.add_argument("--seeds", type=int, nargs="+", default=[0])
            p.add_argument("--budget", type=float, default=None, help="local time cap override (seconds)")
            p.add_argument("--max-epochs", type=float, default=None, help="local epoch cap override")
            p.add_argument("--max-steps", type=int, default=None)
            g = p.add_argument_group("experiments (local only; docs/cookbook.md § Experiments)")
            g.add_argument("--name", default=None, help="run name (default: date-time-codehash)")
            g.add_argument("--note", default=None, help="one line: what this run tests")
            g.add_argument("--who", default=None, help="who ran it (default: $TSARENA_WHO or git user.name)")
            g.add_argument("--set", nargs="+", default=None, metavar="KEY=VALUE",
                           help="override config(task) keys for this run (never counted for a release)")
            g.add_argument("--set-file", nargs="+", default=None, metavar="YAML", help="overrides from YAML files")
            g.add_argument("--log", default="csv", help="csv (default), wandb, tensorboard, none; comma-separated")
            g.add_argument("--wandb-project", default=None)
            g.add_argument("--wandb-entity", default=None, help="your team's W&B entity, for a shared project")
    p = sp.add_parser("compare", help="table of local runs (mean over seeds, ratio to a reference run)")
    p.add_argument("runs", nargs="*", help="run names (default: all, or the last N with --last)")
    p.add_argument("--work", action="append", help="work folder(s); repeat to merge teammates' folders")
    p.add_argument("--ref", default=None, help="reference run for the ratio column (default: the first)")
    p.add_argument("--metric", default="test_wql", help="test_wql (default), val_wql, test_mse, train_s, steps")
    p.add_argument("--last", type=int, default=None)
    p.add_argument("--who", default=None, help="only this teammate's runs")
    p = sp.add_parser("plot", help="validation WQL and training loss curves of runs (needs matplotlib)")
    p.add_argument("runs", nargs="+")
    p.add_argument("--task", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--work", action="append")
    p.add_argument("--out", default="arena_work/plots/curves.png")
    p = sp.add_parser("score")
    p.add_argument("--tasks", default="tasks")
    p.add_argument("--pred", default="arena_work", help="dir containing pred/<task_id>/seed*.npz")
    p = sp.add_parser("lookalike", help="synthetic dev sets shaped like the hidden tasks")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--schema", nargs="+", help="schema names, e.g. hidden_a1 hidden_c2")
    g.add_argument("--all", action="store_true", help="every packaged schema")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-windows", type=int, default=200, help="cap on train windows (val/test get a quarter)")
    p = sp.add_parser("new", help="start a team repository from the template or a starter")
    p.add_argument("dir")
    p.add_argument("--from", dest="source", default="template",
                   help="template (default), constant, dlinear, patchtst or mtan")
    p = sp.add_parser("pack", help="validate, then build the upload zip")
    p.add_argument("dir", nargs="?", default=".")
    p.add_argument("-o", "--output", default="submission.zip")
    p = sp.add_parser("release", help="collect your local results for this exact code, then build the upload zip")
    p.add_argument("dir", nargs="?", default=".")
    p.add_argument("--tasks", default="../tasks", help="root of the built public tasks")
    p.add_argument("--work", action="append", default=None,
                   help="work dir(s) of `tsarena run --local` (repeat to combine machines; default arena_work)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0], help="seeds of the weekly run (default 0)")
    p.add_argument("--only", nargs="+", default=None, help="restrict to these task ids (implies an incomplete file)")
    p.add_argument("--run-missing", action="store_true", help="run missing cells with the official budget first")
    p.add_argument("--device", default="cpu")
    p.add_argument("--partial", action="store_true", help="release even when some cells are missing")
    p.add_argument("-o", "--output", default="../submission.zip")
    p = sp.add_parser("sweep", help="hyper-parameter search on the validation split (never test)")
    p.add_argument("--code", default=".")
    p.add_argument("--tasks", nargs="+", default=["tasks"], help="task dirs or roots of task dirs")
    p.add_argument("--space", required=True, help="YAML file of overrides (see tsarena/sweep.py)")
    p.add_argument("--out", default="arena_work/sweep")
    p.add_argument("--mode", choices=["grid", "random"], default=None)
    p.add_argument("--trials", type=int, default=None, help="random mode: number of trials")
    p.add_argument("--budget", type=float, default=None, help="per-trial budget (seconds)")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--device", default="cpu")
    p.add_argument("--keep-checkpoints", action="store_true")
    p = sp.add_parser("update", help="replace the kit folder with a new version (team code untouched)")
    p.add_argument("zip", nargs="?", default=None,
                   help="ts-arena-<version>.zip from the Student kit page; omit it for a kit cloned with git")
    p.add_argument("--kit", type=Path, default=None, help="kit folder (default: where tsarena is installed from)")
    p.add_argument("--team", type=Path, default=None, help="team folder to check with the new kit")
    p.add_argument("--tasks", type=Path, default=None, help="built tasks folder to check for rebuilds")
    p.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    p.add_argument("--force", action="store_true", help="also reinstall the same or an older version")
    p.add_argument("--no-install", action="store_true", help="unpack only; run pip install -e yourself")
    a = ap.parse_args(argv)
    if a.cmd in ("validate", "smoke", "run", "pack", "release"):
        from .update import notice

        notice()
    return {"fetch": cmd_fetch, "build": cmd_build, "validate": cmd_validate, "smoke": cmd_smoke,
            "run": cmd_run, "score": cmd_score, "compare": cmd_compare, "plot": cmd_plot, "lookalike": cmd_lookalike, "new": cmd_new,
            "pack": cmd_pack, "release": cmd_release, "sweep": cmd_sweep, "update": cmd_update}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
