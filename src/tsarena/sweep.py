"""Local hyper-parameter search on the VALIDATION split (`tsarena sweep`).

Each trial runs the staff loop (`loop.fit`) with a dict of overrides merged over `config(task)`, and
reads the best validation WQL (z-units) it reports. `fit` only reads the train and val splits, so the
test split is never touched. The search space is a YAML file:

    mode: grid            # or random (optional; --mode overrides)
    trials: 8             # random mode: number of trials (optional; --trials overrides)
    space:
      lr: [1.0e-3, 3.0e-4]
      ema: [0, 0.999]
      weight_decay: {uniform: [0.0, 0.1]}  # random mode only
      d_model: {choice: [64, 128]}
      weight_decay: {log_uniform: [1.0e-4, 1.0e-1]}

A top-level mapping without `space` is read as the space itself. Every task also gets a baseline
trial (no overrides). Outputs in --out: results.csv, results.md and best.json (best overrides per task
and across tasks, by mean val WQL relative to the baseline).

The sweep only informs your choice. The submitted `config(task)` must express it as a function of
TaskSpec fields (arithmetic and thresholds), never as per-dataset values (RULES.md § 4).
"""

from __future__ import annotations

import csv
import itertools
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np

from . import loop, store
from .submission import BudgetExceeded, StudentError

REMINDER = ("Reminder: the sweep picks values on validation data only. config(task) must express your final "
            "choice as a function of TaskSpec fields (arithmetic and thresholds, e.g. 'width = 64 if "
            "task.n_channels > 100 else 128'); per-dataset values or lookups are forbidden (RULES.md § 4).")
_FLOAT = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)$")


def _coerce(v):
    """PyYAML reads 1e-3 as a string (YAML 1.1); turn such strings into floats."""
    if isinstance(v, str) and _FLOAT.match(v.strip()):
        return float(v)
    if isinstance(v, list):
        return [_coerce(x) for x in v]
    if isinstance(v, dict):
        return {k: _coerce(x) for k, x in v.items()}
    return v


def load_space(path) -> dict:
    import yaml

    d = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(d, dict):
        raise ValueError("the sweep file must be a mapping")
    d = _coerce(d)
    space = d.get("space", {k: v for k, v in d.items() if k not in ("mode", "trials")})
    if not isinstance(space, dict) or not space:
        raise ValueError("the sweep file has an empty space")
    return {"mode": d.get("mode", "grid"), "trials": d.get("trials"), "space": space}


def _sample(spec, rng: np.random.Generator):
    if isinstance(spec, list):
        return spec[int(rng.integers(len(spec)))]
    if isinstance(spec, dict) and len(spec) == 1:
        (kind, arg), = spec.items()
        if kind == "choice":
            return arg[int(rng.integers(len(arg)))]
        lo, hi = float(arg[0]), float(arg[1])
        if kind == "uniform":
            return float(rng.uniform(lo, hi))
        if kind == "log_uniform":
            return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
        if kind == "int_uniform":
            return int(rng.integers(int(lo), int(hi) + 1))
    if not isinstance(spec, (list, dict)):
        return spec
    raise ValueError(f"unknown space entry {spec!r} (a list, or one of choice/uniform/log_uniform/int_uniform)")


def trials(space: dict, mode: str = "grid", n: int | None = None, seed: int = 0) -> list[dict]:
    """The override dicts of a sweep (without the baseline). Grid needs list values only."""
    keys = sorted(space)
    if mode == "grid":
        vals = []
        for k in keys:
            v = space[k]
            if isinstance(v, dict) and set(v) == {"choice"}:
                v = v["choice"]
            if not isinstance(v, list):
                v = [v]
            vals.append(v)
        return [dict(zip(keys, c)) for c in itertools.product(*vals)]
    if mode != "random":
        raise ValueError(f"mode must be grid or random, got {mode!r}")
    rng = np.random.default_rng([seed, 11])
    return [{k: _sample(space[k], rng) for k in keys} for _ in range(int(n or 8))]


def run_sweep(code_dir, task_dirs: list, space_path, out_dir, mode: str | None = None, n_trials: int | None = None,
              budget_s: float | None = None, max_steps: int | None = None, seeds=(0,), device: str = "cpu",
              keep_checkpoints: bool = False, log=print) -> dict:
    """Run every trial on every task (validation split only); write results.csv, results.md, best.json."""
    sp = load_space(space_path)
    mode = mode or sp["mode"]
    tr = [{}] + trials(sp["space"], mode, n_trials or sp["trials"], seeds[0])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for td in map(Path, task_dirs):
        tid = loop._task_id(td)
        budget = float(budget_s if budget_s is not None else store.read_spec(td).train_budget_s)
        for k, ov in enumerate(tr):
            ws, row = [], {"task": tid, "trial": k, "overrides": json.dumps(ov, sort_keys=True), "error": ""}
            steps, used = [], []
            for s in seeds:
                ck = out / "trials" / tid / f"t{k:03d}_s{s}"
                try:
                    st = loop.fit(td, code_dir, ck, s, budget_s=budget, device=device, max_steps=max_steps,
                                  cfg_overrides=ov or None)
                    ws.append(float(st["best_val_wql"]))
                    steps.append(st["steps"])
                    used.append(st["budget_used_s"])
                except (StudentError, BudgetExceeded) as e:
                    row["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"
                    ws.append(float("inf"))
                if not keep_checkpoints and (ck / "best.pt").exists():
                    (ck / "best.pt").unlink()
            row.update(val_wql=float(np.mean(ws)), steps=int(np.mean(steps)) if steps else 0,
                       budget_used_s=round(float(np.mean(used)), 2) if used else 0.0, seeds=len(seeds))
            rows.append(row)
            log(f"{tid} trial {k} {row['overrides']}: val WQL {row['val_wql']:.4f}{'  ' + row['error'] if row['error'] else ''}")
    if not keep_checkpoints:
        shutil.rmtree(out / "trials", ignore_errors=True)
    best = summarize(rows, tr)
    _write(out, rows, best)
    log(f"wrote {out / 'results.csv'}, {out / 'results.md'}, {out / 'best.json'}")
    log(REMINDER)
    return best


def summarize(rows: list[dict], tr: list[dict]) -> dict:
    by_task: dict[str, list[dict]] = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    per_task, rel = {}, {k: [] for k in range(len(tr))}
    for tid, rs in by_task.items():
        b = min(rs, key=lambda r: r["val_wql"])
        base = next(r["val_wql"] for r in rs if r["trial"] == 0)
        per_task[tid] = {"overrides": json.loads(b["overrides"]), "trial": b["trial"], "val_wql": b["val_wql"],
                         "baseline_val_wql": base}
        for r in rs:
            rel[r["trial"]].append(r["val_wql"] / base if math.isfinite(base) and base > 0 else float("inf"))
    mean_rel = {k: float(np.mean(v)) if v else float("inf") for k, v in rel.items()}
    k_best = min(mean_rel, key=mean_rel.get)
    return {"per_task": per_task,
            "across_tasks": {"trial": k_best, "overrides": tr[k_best], "mean_val_wql_vs_baseline": mean_rel[k_best]},
            "mean_val_wql_vs_baseline": {str(k): v for k, v in mean_rel.items()},
            "note": REMINDER}


def _write(out: Path, rows: list[dict], best: dict) -> None:
    cols = ["task", "trial", "overrides", "val_wql", "steps", "budget_used_s", "seeds", "error"]
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    lines = ["# Sweep results (validation split)", "", "| task | trial | overrides | val WQL | steps | error |",
             "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['task']} | {r['trial']} | `{r['overrides']}` | {r['val_wql']:.4f} | {r['steps']} | {r['error']} |")
    a = best["across_tasks"]
    lines += ["", (f"Best across tasks: trial {a['trial']} `{json.dumps(a['overrides'], sort_keys=True)}` "
                   f"(mean val WQL / baseline {a['mean_val_wql_vs_baseline']:.4f})."), "", REMINDER, ""]
    (out / "results.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "best.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
