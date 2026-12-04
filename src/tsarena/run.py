"""Container entry point: `python -m tsarena.run {smoke,fit,predict,recheck}`.

Neutral default paths: /code (submission), /data (one task dir), /ckpt, /out.
Exit codes: 0 ok, 1 infrastructure error, 2 student error, 3 budget exceeded.

Statelessness check: `recheck` re-predicts a random subset of test windows one at a time,
in shuffled order, from best.pt. On the runner it is its own sandboxed phase and the host compares
(`loop.recheck_compare`). Locally, `predict --recheck-frac 0.02` starts `recheck` in a fresh Python
process after predicting and compares; a mismatch is a student error (exit 2, "stateful").
On the evaluator this module runs inside the course team's sandbox.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

from . import loop
from .submission import BudgetExceeded, StudentError

EXIT_OK, EXIT_INFRA, EXIT_STUDENT, EXIT_BUDGET = 0, 1, 2, 3
SMOKE_STEPS = 5


def smoke(code, data, ckpt, out, seed: int = 0, device: str = "cpu", max_steps: int = SMOKE_STEPS) -> dict:
    """Tiny fit (a few steps) then predict on one task dir; returns the fit stats and the pred path."""
    st = loop.fit(data, code, ckpt, seed, device=device, max_steps=max_steps)
    pred = loop.predict(data, code, ckpt, out, seed, device=device)
    return {"steps": st["steps"], "params": st["params"], "best_val_wql": st["best_val_wql"], "pred": str(pred)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tsarena.run")
    ap.add_argument("phase", choices=["smoke", "fit", "predict", "recheck"])
    ap.add_argument("--code", default="/code")
    ap.add_argument("--data", default="/data")
    ap.add_argument("--ckpt", default="/ckpt")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--budget", type=float, default=None, help="override the task's budget (seconds)")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--recheck-frac", type=float, default=0.0,
                    help="predict: re-predict this share of windows (min 4) in a fresh process and compare")
    ap.add_argument("--idx-seed", type=int, default=0, help="recheck: seed of the window subset")
    ap.add_argument("--compare", default=None, help="recheck: compare with this prediction file (exit 2 on mismatch)")
    a = ap.parse_args(argv)
    try:
        if a.phase == "smoke":
            res = smoke(a.code, a.data, a.ckpt, a.out, a.seed, a.device, a.max_steps or SMOKE_STEPS)
        elif a.phase == "fit":
            st = loop.fit(a.data, a.code, a.ckpt, a.seed, budget_s=a.budget, device=a.device, max_steps=a.max_steps)
            res = {k: st[k] for k in ("steps", "params", "best_val_wql", "budget_used_s", "stop_reason")}
        elif a.phase == "recheck":
            frac = a.recheck_frac or loop.RECHECK_FRAC
            rp = loop.recheck(a.data, a.code, a.ckpt, a.out, a.seed, device=a.device, frac=frac,
                              idx_seed=a.idx_seed, budget_s=a.budget)
            res = {"recheck": str(rp)}
            if a.compare:
                res.update(_compare(a.data, a.compare, rp))
        else:
            pred, info = loop.predict_with_info(a.data, a.code, a.ckpt, a.out, a.seed, device=a.device,
                                                budget_s=a.budget)
            res = {"pred": str(pred), "ms_per_window": info["ms_per_window"]}
            if a.recheck_frac > 0:
                res.update(_fresh_recheck(a, pred))
    except StudentError as e:
        print(f"STUDENT ERROR: {e}", file=sys.stderr)
        return EXIT_STUDENT
    except BudgetExceeded as e:
        print(f"BUDGET EXCEEDED: {e}", file=sys.stderr)
        return EXIT_BUDGET
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return EXIT_INFRA
    print(json.dumps(res))
    return EXIT_OK


def _compare(data, pred, rp) -> dict:
    cmp = loop.recheck_compare(data, pred, rp)
    if not cmp["ok"]:
        raise StudentError(f"stateful: {cmp['n_bad']} of {cmp['n_windows']} re-predicted windows differ "
                           f"(max abs diff {cmp['max_abs']:.3g} z-units); forward must not keep state across calls")
    return {"recheck_ok": True, "recheck_windows": cmp["n_windows"], "recheck_max_abs": cmp["max_abs"]}


def _fresh_recheck(a, pred) -> dict:
    """Run `recheck` in a new Python process (fresh model, fresh module state), then compare here."""
    import secrets

    out = Path(a.out) / "_recheck"
    cmd = [sys.executable, "-m", "tsarena.run", "recheck", "--code", a.code, "--data", a.data, "--ckpt", a.ckpt,
           "--out", str(out), "--seed", str(a.seed), "--device", a.device, "--recheck-frac", str(a.recheck_frac),
           "--idx-seed", str(secrets.randbelow(2**31))]
    if a.budget is not None:
        cmd += ["--budget", str(a.budget)]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in [str(Path(loop.__file__).resolve().parents[1]),
                                                                  os.environ.get("PYTHONPATH", "")] if p)}
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if r.returncode != EXIT_OK:
        sys.stderr.write(r.stderr[-4000:])
        if r.returncode == EXIT_STUDENT:
            raise StudentError("recheck process failed (see above)")
        if r.returncode == EXIT_BUDGET:
            raise BudgetExceeded("recheck exceeded the predict budget")
        raise RuntimeError(f"recheck process exited with {r.returncode}")
    return _compare(a.data, pred, out / "recheck" / f"seed{a.seed}.npz")


if __name__ == "__main__":
    sys.exit(main())
