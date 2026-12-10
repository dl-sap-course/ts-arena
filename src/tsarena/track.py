"""Experiment tracking for local runs (`tsarena run --local`, `tsarena sweep`). Never used by the evaluator.

Default (`--log csv`): every (task, seed) cell of a run writes

    <work>/runs/<run>/<task_id>/seed<s>/metrics.csv   the curves (train loss, lr, steps/s, val WQL, ...)
    <work>/runs/<run>/<task_id>/seed<s>/meta.json     who, note, config, overrides, code hash, kit version
    <work>/runs/index.jsonl                           one line per finished cell (read by `tsarena compare`)

Optional backends, combined with commas (`--log csv,wandb`):
    wandb        `pip install wandb` and `wandb login`; one W&B run per cell, grouped by run name.
                 Project: --wandb-project or $WANDB_PROJECT (default "ts-arena"); a shared team project:
                 $WANDB_ENTITY or --wandb-entity.
    tensorboard  `pip install tensorboard`; event files under <work>/tb/<run>/<task_id>/seed<s>/.

Tracking only observes: it never changes what the loop computes. Its small cost counts in the local budget.
Only log public tasks and look-alikes: hidden tasks never run on your machine.
"""

from __future__ import annotations

import csv
import getpass
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

from . import __version__

BACKENDS = ("csv", "wandb", "tensorboard", "none")
COLUMNS = ["step", "time_s", "phase", "train_loss", "lr", "steps_per_s", "synthetic_share", "val_wql",
           "best_val_wql", "mem_mb"]
INDEX = Path("runs") / "index.jsonl"
_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def parse_backends(spec: str | None) -> list[str]:
    names = [s.strip().lower() for s in (spec or "csv").split(",") if s.strip()]
    bad = [n for n in names if n not in BACKENDS]
    if bad:
        raise ValueError(f"unknown --log backend {bad}; choose from {', '.join(BACKENDS)}")
    return [] if "none" in names else names


def check_backends(backends: list[str]) -> None:
    """Fail before any training when an optional backend's package is missing (RuntimeError with the fix)."""
    if "wandb" in backends:
        try:
            import wandb  # noqa: F401
        except ImportError as e:
            raise RuntimeError("--log wandb needs the wandb package: pip install wandb, then wandb login") from e
    if "tensorboard" in backends:
        try:
            from torch.utils.tensorboard import SummaryWriter  # noqa: F401
        except ImportError as e:
            raise RuntimeError("--log tensorboard needs the tensorboard package: pip install tensorboard") from e


def safe_name(s: str) -> str:
    return _NAME_RE.sub("-", s).strip("-.")[:80] or "run"


def default_name(code_hash: str | None) -> str:
    return time.strftime("%Y%m%d-%H%M%S") + (f"-{code_hash[:7]}" if code_hash else "")


def default_who(code_dir=None) -> str:
    """$TSARENA_WHO, else the git user.name of the team repository, else the login name."""
    if os.environ.get("TSARENA_WHO"):
        return os.environ["TSARENA_WHO"]
    try:
        r = subprocess.run(["git", "config", "user.name"], cwd=code_dir or ".", capture_output=True, text=True,
                           timeout=5, check=False)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        return getpass.getuser()
    except (OSError, KeyError):
        return "me"


def parse_sets(items: list[str] | None, files: list[str] | None = None) -> dict:
    """`--set key=value` pairs (values parsed as YAML: 3e-4, true, [1, 2], relu) over `--set-file` mappings."""
    import yaml

    from .sweep import _coerce  # PyYAML reads 3e-4 as a string; same fix as sweep files

    out: dict = {}
    for f in files or []:
        d = yaml.safe_load(Path(f).read_text())
        if d is None:
            continue
        if not isinstance(d, dict):
            raise ValueError(f"{f}: --set-file needs a mapping of config keys to values")  # noqa: TRY004
        out.update(_coerce(d))
    for it in items or []:
        if "=" not in it:
            raise ValueError(f"--set {it!r}: use key=value")
        k, v = it.split("=", 1)
        if not k.strip():
            raise ValueError(f"--set {it!r}: empty key")
        out[k.strip()] = _coerce(yaml.safe_load(v)) if v.strip() else ""
    return json.loads(json.dumps(out, sort_keys=True))  # JSON-clean, like the sweep's overrides


class _Csv:
    def __init__(self, d: Path):
        d.mkdir(parents=True, exist_ok=True)
        self.f = open(d / "metrics.csv", "w", newline="", encoding="utf-8")  # noqa: SIM115 (closed in finish)
        self.w = csv.DictWriter(self.f, fieldnames=COLUMNS, extrasaction="ignore")
        self.w.writeheader()

    def log(self, row: dict) -> None:
        self.w.writerow({k: _fmt(row.get(k)) for k in COLUMNS})
        self.f.flush()

    def finish(self, summary: dict) -> None:
        self.f.close()


class _Wandb:
    """Created before the budget clock starts (wandb.init can take seconds); the config is added in start()."""

    def __init__(self, meta: dict, project: str | None, entity: str | None):
        try:
            import wandb
        except ImportError as e:
            raise RuntimeError("--log wandb needs the wandb package: pip install wandb, then wandb login") from e
        self.run = wandb.init(project=project or os.environ.get("WANDB_PROJECT") or "ts-arena",
                              entity=entity or os.environ.get("WANDB_ENTITY") or None,
                              group=meta["run"], job_type=meta["task_id"],
                              name=f"{meta['run']}/{meta['task_id']}/s{meta['seed']}",
                              notes=meta.get("note") or None, tags=[meta["task_id"], meta.get("who") or "me"],
                              config=self.config(meta))

    @staticmethod
    def config(meta: dict) -> dict:
        return {k: meta[k] for k in ("cfg", "overrides", "code_hash", "kit_version", "who", "task_id", "seed",
                                     "regime", "budget_s", "params", "trainable_params") if k in meta}

    def start(self, meta: dict) -> None:
        self.run.config.update(self.config(meta), allow_val_change=True)

    def log(self, row: dict) -> None:
        d = {f"{row['phase']}/{k}": v for k, v in row.items()
             if k not in ("step", "phase") and isinstance(v, int | float) and math.isfinite(v)}
        self.run.log(d, step=int(row["step"]))

    def finish(self, summary: dict) -> None:
        self.run.summary.update({k: v for k, v in summary.items() if isinstance(v, int | float | str)})
        self.run.finish()


class _Tensorboard:
    def __init__(self, d: Path):
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as e:
            raise RuntimeError("--log tensorboard needs the tensorboard package: pip install tensorboard") from e
        self.w = SummaryWriter(log_dir=str(d))

    def log(self, row: dict) -> None:
        for k, v in row.items():
            if k not in ("step", "phase") and isinstance(v, int | float) and math.isfinite(v):
                self.w.add_scalar(f"{row['phase']}/{k}", v, int(row["step"]))

    def finish(self, summary: dict) -> None:
        self.w.close()


def _fmt(v):
    if isinstance(v, float):
        return "" if not math.isfinite(v) else f"{v:.6g}"
    return "" if v is None else v


class Tracker:
    """One (run, task, seed) cell. `log(row)` from the loop; `finish(summary)` once, by the caller."""

    def __init__(self, work, run: str, task_id: str, seed: int, backends: list[str], meta: dict,
                 wandb_project: str | None = None, wandb_entity: str | None = None):
        self.work, self.run, self.task_id, self.seed = Path(work), run, task_id, seed
        self.dir = self.work / "runs" / run / task_id / f"seed{seed}"
        self.meta = {"run": run, "task_id": task_id, "seed": seed, "kit_version": __version__,
                     "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **meta}
        self.sinks = []
        if "csv" in backends:
            self.sinks.append(_Csv(self.dir))
        if "tensorboard" in backends:
            self.sinks.append(_Tensorboard(self.work / "tb" / run / task_id / f"seed{seed}"))
        self.backends = list(backends)
        if "wandb" in backends:
            self.sinks.append(_Wandb(self.meta, wandb_project, wandb_entity))
        self._started = False

    def start(self, info: dict) -> None:
        """Called by the loop once the config and model exist (cfg, params, regime, budget)."""
        self.meta.update(info)
        for s in self.sinks:
            if hasattr(s, "start"):
                s.start(self.meta)
        if "csv" in self.backends:
            (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=2, default=str))
        self._started = True

    def log(self, row: dict) -> None:
        for s in self.sinks:
            s.log(row)

    def finish(self, summary: dict) -> None:
        if not self._started:  # failed before the loop started (e.g. config error): still record the cell
            self.start({})
        for s in self.sinks:
            s.finish(summary)
        line = {"run": self.run, "who": self.meta.get("who"), "note": self.meta.get("note"),
                "task_id": self.task_id, "seed": self.seed, "overrides": self.meta.get("overrides") or {},
                "code_hash": self.meta.get("code_hash"), "kit_version": __version__,
                "budget_s": self.meta.get("budget_s"), "max_steps": self.meta.get("max_steps"),
                "device": self.meta.get("device"), "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **summary}
        p = self.work / INDEX
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(line, default=str) + "\n")


# ------------------------------------------------------------------------------------------------ compare


def read_index(works) -> list[dict]:
    rows = []
    for w in works:
        p = Path(w) / INDEX if Path(w).is_dir() else Path(w)
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _finite(xs):
    return [x for x in xs if isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)]


def _mean(xs):
    xs = _finite(xs)
    return sum(xs) / len(xs) if xs else None


def _std(xs):
    """Sample standard deviation (n - 1), as the grading guide asks for mean ± std over seeds."""
    xs = _finite(xs)
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def compare(rows: list[dict], runs: list[str] | None = None, ref: str | None = None, metric: str = "test_wql",
            last: int | None = None, who: str | None = None) -> str:
    """A Markdown table: one row per run, one column per task (mean ± std over seeds), the mean ratio to `ref`."""
    if who:
        rows = [r for r in rows if r.get("who") == who]
    if runs:
        rows = [r for r in rows if r.get("run") in runs]
    order = []
    for r in sorted(rows, key=lambda r: str(r.get("finished_at", ""))):
        if r.get("run") not in order:
            order.append(r.get("run"))
    if runs:
        order = [x for x in runs if x in order]
    elif last:
        order = order[-last:]
    if not order:
        return "no runs found (run `tsarena run --local` first, or pass --work for each folder)"
    tasks = sorted({r["task_id"] for r in rows if r.get("run") in order})
    cell, info = {}, {}
    for name in order:
        rs = [r for r in rows if r.get("run") == name]
        last_row = max(rs, key=lambda r: str(r.get("finished_at", "")))
        info[name] = {"who": last_row.get("who") or "", "note": last_row.get("note") or "",
                      "overrides": json.dumps(last_row.get("overrides") or {}, sort_keys=True)[1:-1],
                      "errors": sum(1 for r in rs if r.get("error")),
                      "setup": sorted({(r.get("max_steps"), r.get("budget_s") if r.get("max_steps") is None else None,
                                        r.get("device")) for r in rs if not r.get("error")}, key=str)}
        for t in tasks:
            vals = _finite([r.get(metric) for r in rs if r["task_id"] == t and not r.get("error")])
            cell[(name, t)] = (_mean(vals), _std(vals), len(vals))
    ref = ref if ref in order else order[0]
    few = sorted({name for (name, t), (_, _, n) in cell.items() if 0 < n < 3})
    lines = [(f"Metric: `{metric}`, mean ± std over seeds (n = seeds), lower is better. "
              f"Ratio: mean over the tasks both runs have of run / `{ref}`."), "",
             "| run | who | " + " | ".join(tasks) + f" | ratio to {ref} | overrides | note |",
             "|" + " --- |" * (len(tasks) + 5)]
    for name in order:
        vals, ratios = [], []
        for t in tasks:
            m, sd, n = cell[(name, t)]
            r0 = cell[(ref, t)][0]
            vals.append("" if m is None else f"{m:.4f}" + (f" ± {sd:.4f}" if sd is not None else "") + f" (n={n})")
            if m is not None and r0:
                ratios.append(m / r0)
        rel = _mean(ratios)
        err = f" ({info[name]['errors']} failed)" if info[name]["errors"] else ""
        lines.append(f"| {name}{err} | {info[name]['who']} | " + " | ".join(vals) +
                     f" | {'' if rel is None else f'{rel:.3f}'} | {info[name]['overrides']} | "
                     f"{info[name]['note'].replace('|', '/')} |")
    setups = {name: info[name]["setup"] for name in order}
    if len({json.dumps(v) for v in setups.values()}) > 1:
        lines += ["", "Warning: these runs used different budgets, step caps or devices: "
                      + "; ".join(f"{n}: " + ", ".join(_setup(x) for x in v) for n, v in setups.items())
                      + ". Compare only runs trained under the same conditions."]
    if few:
        lines += ["", (f"Fewer than 3 seeds in: {', '.join(few)}. Use at least 3 (`--seeds 0 1 2`) before trusting "
                       "a difference; with fewer, it may be noise.")]
    return "\n".join(lines)


def _setup(x) -> str:
    steps, budget, device = x
    return (f"{steps} steps" if steps is not None else f"{budget:g} s" if budget else "?") + f" on {device or '?'}"


def read_metrics(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot(works, runs: list[str], task_id: str, out, seed: int = 0) -> Path:
    """Validation WQL and training loss against time, one line per run (needs matplotlib)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise RuntimeError("tsarena plot needs matplotlib: pip install matplotlib") from e
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    found = 0
    for name in runs:
        for w in works:
            p = Path(w) / "runs" / name / task_id / f"seed{seed}" / "metrics.csv"
            if not p.exists():
                continue
            rows = read_metrics(p)
            v = [(float(r["time_s"]), float(r["val_wql"])) for r in rows if r["phase"] == "val" and r["val_wql"]]
            t = [(float(r["time_s"]), float(r["train_loss"])) for r in rows if r["phase"] == "train" and r["train_loss"]]
            if v:
                a1.plot(*zip(*v), marker=".", label=name)
            if t:
                a2.plot(*zip(*t), label=name)
            found += 1
            break
    if not found:
        plt.close(fig)
        raise FileNotFoundError(f"no metrics.csv for {task_id} seed {seed} in runs {runs}")
    a1.set(title=f"{task_id}: validation WQL", xlabel="seconds", ylabel="WQL")
    a2.set(title="training loss", xlabel="seconds", ylabel="loss")
    a1.legend(fontsize=8)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out
