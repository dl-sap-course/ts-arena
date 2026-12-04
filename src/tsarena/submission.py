"""Load a student submission (`<code_dir>/submission/model.py`) and call its hooks safely.

Required: `build_model(cfg, task) -> torch.nn.Module` and `config(task) -> dict` (JSON-able, with
`"view"` in `task.views`). Optional: `loss(pred, target, mask)`, `configure_optimizers(model, cfg)`
returning `(optimizer, lr_multiplier(progress))`, `synthetic_batches(cfg, task, rng)`,
`augment(batch, rng, progress) -> batch` (real training batches only) and
`train_step(model, batch, optimizer, loss_fn, progress) -> float` (replaces the default step).

The submission folder is imported as a fresh, uniquely named package, so relative imports between
`submission/*.py` files work and two submissions loaded in one process do not share modules.
"""

from __future__ import annotations

import importlib
import itertools
import json
import sys
import traceback
import types
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .api import TaskSpec

REQUIRED = ("build_model", "config")
OPTIONAL = ("loss", "configure_optimizers", "synthetic_batches", "augment", "train_step")
_counter = itertools.count()


class StudentError(RuntimeError):
    """An error caused by the submission (exit code 2)."""


class BudgetExceeded(RuntimeError):
    """The submission used more than its time budget (exit code 3)."""


@dataclass
class Submission:
    module: types.ModuleType
    build_model: Callable
    config: Callable
    loss: Callable | None = None
    configure_optimizers: Callable | None = None
    synthetic_batches: Callable | None = None
    augment: Callable | None = None
    train_step: Callable | None = None


def student_call(what: str, fn, *args, **kwargs):
    """Call student code; any exception becomes a StudentError naming the hook."""
    try:
        return fn(*args, **kwargs)
    except (StudentError, BudgetExceeded):
        raise
    except Exception as e:
        tb = traceback.format_exc(limit=-6)
        raise StudentError(f"{what} failed: {type(e).__name__}: {e}\n{tb}") from e


def load_submission(code_dir) -> Submission:
    sub_dir = Path(code_dir) / "submission"
    if not (sub_dir / "model.py").is_file():
        raise StudentError(f"missing {sub_dir / 'model.py'}")
    pkg_name = f"_tsarena_submission_{next(_counter)}"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(sub_dir)]
    pkg.__package__ = pkg_name
    sys.modules[pkg_name] = pkg
    mod = student_call("import submission/model.py", importlib.import_module, f"{pkg_name}.model")
    missing = [n for n in REQUIRED if not callable(getattr(mod, n, None))]
    if missing:
        raise StudentError(f"submission/model.py must define {', '.join(missing)}")
    hooks = {}
    for n in OPTIONAL:
        h = getattr(mod, n, None)
        if h is not None and not callable(h):
            raise StudentError(f"{n} is defined but not callable")
        hooks[n] = h
    return Submission(module=mod, build_model=mod.build_model, config=mod.config, **hooks)


def checked_config(sub: Submission, task: TaskSpec) -> dict:
    """Call config(task) twice; it must be pure, JSON-able, and name a view in task.views."""
    cfg = student_call("config", sub.config, task)
    if not isinstance(cfg, dict):
        raise StudentError(f"config(task) must return a dict, got {type(cfg).__name__}")
    try:
        enc = json.dumps(cfg, sort_keys=True)
    except (TypeError, ValueError) as e:
        raise StudentError(f"config(task) is not JSON-serializable: {e}") from e
    again = json.dumps(student_call("config", sub.config, task), sort_keys=True)
    if again != enc:
        raise StudentError("config(task) is not pure: two calls returned different dicts")
    if cfg.get("view") not in task.views:
        raise StudentError(f"config(task)['view'] must be one of {list(task.views)}, got {cfg.get('view')!r}")
    return json.loads(enc)

