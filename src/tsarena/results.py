"""Self-reported results: the ledger that `tsarena run --local` appends to, and the results file of a release.

A team that runs its own evaluation uploads its scores together with its code. The board shows them as
"self-reported" (unranked) until the course team's evaluator has run the same code; the evaluator's scores then
replace them, and a large gap between the two is flagged for review (RULES.md § 5.2).

Ledger: `<work>/results/ledger.jsonl`, one JSON line per finished (task, seed) cell, appended, never rewritten.
Each line carries the code hash of the team repository at the time of the run, the task fingerprint and the
budget, so `tsarena release` can tell which cells belong to the code being released:

- same `code_hash` as the repository now, official budget (no `--budget` / `--max-steps`) -> usable;
- other code hash -> stale (the code changed since that run);
- the latest usable cell wins, never the best one; `attempts` counts the usable runs of each cell, so a cell run
  again and again shows in the file;
- `--budget` or `--max-steps` set -> development run, never released.

Ledgers from several machines can be combined (`tsarena release --work A --work B`); for each (task, seed) the
latest usable cell wins.

Results file: `results/results.json` in the team repository and in the upload zip (format `FORMAT`). Written
only by `tsarena release`; `check_results` is the shared checker (the kit before packing, the course's intake
after upload).

Code hash = sha256 over the sorted file names of `submission/` and `team.yaml` as they go into the zip, each as
`name + NUL + sha256(bytes)`. The board computes the same hash from the uploaded zip, so results never attach to
code other than the code they were produced with.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from . import __version__

FORMAT = "tsarena-results/1"
LEDGER = Path("results") / "ledger.jsonl"
RESULTS_DIR = "results"
RESULTS_FILE = "results/results.json"
SUMMARY_FILE = "results/RESULTS.md"
MAX_RESULTS_BYTES = 512 * 1024
CODE_ROOTS = ("submission", "team.yaml")
METRICS = ("test_wql", "test_mse", "val_wql", "crossing_share")
CELL_FIELDS = ("task_id", "seed", "status", *METRICS, "n_windows", "steps", "train_s", "budget_s", "params",
               "device", "task_fingerprint", "kit_version", "finished_at", "pred_sha256", "attempts", "error")


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# ------------------------------------------------------------------------------------------------ hashes


def code_files(repo) -> list[Path]:
    """The code part of the upload zip (`submission/`, `team.yaml`), same selection as `tsarena pack`."""
    from .cli import pack_files

    repo = Path(repo)
    return [f for f in pack_files(repo) if f.relative_to(repo).parts[0] in CODE_ROOTS]


def tree_hash(files: dict[str, bytes]) -> str:
    """Hash of {posix name: bytes}; equals the board's content hash of the same files."""
    h = hashlib.sha256()
    for name in sorted(files):
        h.update(name.encode() + b"\0" + hashlib.sha256(files[name]).digest())
    return h.hexdigest()


def code_hash(repo) -> str:
    repo = Path(repo)
    return tree_hash({f.relative_to(repo).as_posix(): f.read_bytes() for f in code_files(repo)})


_FP_CACHE: dict[tuple, str] = {}


def task_fingerprint(task_dir) -> str:
    """Identity of a built task: its spec and the arrays of its test split (not the npz bytes, which carry
    timestamps). Two builds of the same task with the same kit give the same fingerprint."""
    d = Path(task_dir)
    files = [d / "spec.json", d / "test_ctx.npz", d / "test_targets.npz"]
    key = tuple((str(f), f.stat().st_mtime_ns, f.stat().st_size) for f in files if f.exists())
    if key in _FP_CACHE:
        return _FP_CACHE[key]
    h = hashlib.sha256((d / "spec.json").read_bytes())
    for f in files[1:]:
        if not f.exists():
            h.update(b"missing:" + f.name.encode())
            continue
        with np.load(f, allow_pickle=False) as z:
            for k in sorted(z.files):
                a = np.ascontiguousarray(z[k])
                h.update(f"{f.name}/{k}/{a.dtype.str}/{a.shape}".encode())
                h.update(a.tobytes())
    _FP_CACHE[key] = out = h.hexdigest()
    return out


def file_sha256(path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


# ------------------------------------------------------------------------------------------------ ledger


def environment(device: str | None = None) -> dict:
    env = {"python": platform.python_version(), "platform": platform.platform(terse=True), "kit_version": __version__}
    try:
        import torch

        env["torch"] = torch.__version__
        if device and str(device).startswith("cuda") and torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(torch.device(device))
    except Exception as e:  # noqa: BLE001 - environment info is optional
        env["torch"] = f"unavailable ({type(e).__name__})"
    return env


def _clean(v):
    if isinstance(v, float | np.floating):
        v = float(v)
        return v if math.isfinite(v) else None
    if isinstance(v, np.integer):
        return int(v)
    return v


def append_ledger(work, cell: dict) -> Path:
    """Append one cell (flushed and fsynced: an interrupted run keeps the cells it finished)."""
    p = Path(work) / LEDGER
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({k: _clean(v) for k, v in cell.items()}, sort_keys=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())
    return p


def read_ledgers(works) -> tuple[list[dict], list[str]]:
    """All cells of the ledgers under each work dir (or ledger file), and warnings for unreadable lines."""
    cells, warn = [], []
    for w in works:
        p = Path(w)
        p = p if p.is_file() else p / LEDGER
        if not p.exists():
            warn.append(f"{p}: no ledger (run `tsarena run --local` with --work {w} first)")
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                c = json.loads(line)
            except json.JSONDecodeError:
                warn.append(f"{p}:{i}: unreadable line (a run killed while writing?); ignored")
                continue
            if isinstance(c, dict):
                c["_source"] = f"{p}:{i}"
                cells.append(c)
    return cells, warn


def official(cell: dict) -> bool:
    """Run with the task's own budget, no step cap and no --set overrides (what the evaluator does)."""
    return not cell.get("budget_override") and cell.get("max_steps") is None and not cell.get("overrides")


def collect(cells: list[dict], code_hash_now: str, tasks: dict[str, str], seeds: list[int]) -> dict:
    """Pick, per required (task, seed), the latest usable ledger cell.

    `tasks`: task_id -> fingerprint of the local build. Returns dict(chosen, missing, stale, dev, other_build)
    where `chosen` maps (task_id, seed) -> cell and the other entries list (task_id, seed) with the reason."""
    want = {(t, s) for t in tasks for s in seeds}
    chosen, stale, dev, other_build, attempts = {}, set(), set(), set(), {}
    for c in sorted(cells, key=lambda c: str(c.get("finished_at", ""))):
        k = (c.get("task_id"), c.get("seed"))
        if k not in want:
            continue
        if c.get("code_hash") != code_hash_now:
            stale.add(k)
        elif not official(c):
            dev.add(k)
        elif c.get("task_fingerprint") != tasks[k[0]]:
            other_build.add(k)
        else:
            attempts[k] = attempts.get(k, 0) + 1
            chosen[k] = {**c, "attempts": attempts[k]}  # official runs of this code for the cell, all kept
    missing = sorted(want - set(chosen))
    return {"chosen": chosen, "missing": missing, "stale": sorted(stale - set(chosen)),
            "dev": sorted(dev - set(chosen)), "other_build": sorted(other_build - set(chosen))}


# ------------------------------------------------------------------------------------------------ results file


def build_results(chosen: dict, code_hash_now: str, tasks: list[str], seeds: list[int], env: dict) -> dict:
    cells = []
    for (tid, seed) in sorted(chosen):
        c = chosen[(tid, seed)]
        cells.append({k: _clean(c.get(k)) for k in CELL_FIELDS})
    n_ok = sum(c["status"] == "ok" for c in cells)
    return {
        "format": FORMAT,
        "created_at": now_iso(),
        "kit_version": __version__,
        "code_hash": code_hash_now,
        "seeds": list(seeds),
        "tasks": sorted(tasks),
        "complete": len(cells) == len(tasks) * len(seeds),
        "summary": {"cells": len(cells), "ok": n_ok, "failed": len(cells) - n_ok,
                    "missing": len(tasks) * len(seeds) - len(cells)},
        "environment": env,
        "cells": cells,
    }


def _num_ok(v, lo=0.0) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) and v >= lo


def check_results(obj, code_hash_expected: str | None = None, task_ids=None, seeds=None,
                  budgets: dict[str, float] | None = None, fingerprints: dict[str, str] | None = None) -> list[str]:
    """Errors of a results object (empty list = acceptable). Optional expectations, given by whoever knows them:
    the code hash of the uploaded code, the task ids and seeds of the weekly run, the official train budget per
    task (a cell above it is refused) and the fingerprint of each task as the evaluator built it."""
    err = []
    if not isinstance(obj, dict):
        return ["results.json is not a JSON object"]
    if obj.get("format") != FORMAT:
        err.append(f"format is {obj.get('format')!r}, expected {FORMAT!r} (made by an old kit? run `tsarena release` "
                   f"again)")
    if code_hash_expected is not None and obj.get("code_hash") != code_hash_expected:
        err.append("code_hash does not match the code in this zip: the results were made with other code "
                   "(run `tsarena release` again after your last change)")
    cells = obj.get("cells")
    if not isinstance(cells, list):
        return [*err, "cells is not a list"]
    seen = set()
    task_ids = set(task_ids) if task_ids is not None else None
    seeds = set(seeds) if seeds is not None else None
    for i, c in enumerate(cells):
        where = f"cells[{i}]"
        if not isinstance(c, dict):
            err.append(f"{where}: not an object")
            continue
        tid, seed = c.get("task_id"), c.get("seed")
        where = f"{where} ({tid}, seed {seed})"
        if not isinstance(tid, str) or not isinstance(seed, int) or isinstance(seed, bool):
            err.append(f"{where}: task_id must be a string and seed an integer")
            continue
        if (tid, seed) in seen:
            err.append(f"{where}: duplicate cell")
        seen.add((tid, seed))
        if task_ids is not None and tid not in task_ids:
            err.append(f"{where}: unknown public task")
        if seeds is not None and seed not in seeds:
            err.append(f"{where}: seed not used by the weekly run ({sorted(seeds)})")
        if c.get("status") not in ("ok", "failed"):
            err.append(f"{where}: status must be ok or failed")
        elif c["status"] == "ok":
            for m in ("test_wql", "test_mse"):
                if not _num_ok(c.get(m)):
                    err.append(f"{where}: {m} must be a finite number >= 0")
            if c.get("crossing_share") is not None and not _num_ok(c.get("crossing_share")):
                err.append(f"{where}: crossing_share must be a finite number >= 0")
        b = c.get("budget_s")
        if not _num_ok(b) or b <= 0:
            err.append(f"{where}: budget_s missing")
        elif budgets and tid in budgets and b > budgets[tid] * 1.0001:
            err.append(f"{where}: budget {b:g} s is above the official {budgets[tid]:g} s")
        if fingerprints and tid in fingerprints and c.get("task_fingerprint") != fingerprints[tid]:
            err.append(f"{where}: task built differently from the course's copy (rebuild the tasks with the "
                       f"current kit: `tsarena build`)")
    return err


def summary_markdown(obj: dict, missing=(), stale=(), dev=(), other_build=()) -> str:
    """Human-readable companion of results.json (RESULTS.md); never read by the board."""
    s = obj["summary"]
    lines = ["# Self-reported results", "",
             (f"Made by `tsarena release` on {obj['created_at']} (kit {obj['kit_version']}). Do not edit: the board "
              f"reads `results.json`, and this file is rewritten on every release."), "",
             f"- Code hash: `{obj['code_hash'][:16]}…`",
             (f"- Cells: {s['cells']} of {s['cells'] + s['missing']} ({s['ok']} ok, {s['failed']} failed, "
              f"{s['missing']} missing){'' if obj['complete'] else ' — incomplete: no composite score on the board'}"),
             f"- Environment: {', '.join(f'{k} {v}' for k, v in obj['environment'].items())}", "",
             "| Task | Seed | Status | Test WQL | Test MSE | Val WQL | Train (s) | Steps | Device |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]

    def f(v, fmt):
        return "" if v is None else format(v, fmt)

    for c in obj["cells"]:
        lines.append(f"| {c['task_id']} | {c['seed']} | {c['status']} | {f(c.get('test_wql'), '.4f')} | "
                     f"{f(c.get('test_mse'), '.4f')} | {f(c.get('val_wql'), '.4f')} | {f(c.get('train_s'), '.0f')} | "
                     f"{f(c.get('steps'), 'd')} | {c.get('device') or ''} |")
    for title, keys in (("Missing", missing), ("Not used: run with older code", stale),
                        ("Not used: development budget (--budget / --max-steps)", dev),
                        ("Not used: task built differently (rebuild the tasks)", other_build)):
        if keys:
            lines += ["", f"**{title}:** " + ", ".join(f"{t} (seed {s})" for t, s in keys)]
    return "\n".join(lines) + "\n"
