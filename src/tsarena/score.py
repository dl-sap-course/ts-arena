"""Scoring: per-task WQL and median MSE, references, R / I / C and the final score.

Definitions follow RULES.md § 2.

Per target, with values in z-units (train-split mean and std per channel, so dividing raw errors by the
train std is the same as working in z-units):

    WQL(y, q) = 2 * mean_tau rho_tau(y - q_tau),   rho_tau(d) = max(tau * d, (tau - 1) * d)

This is a quantile approximation of CRPS on sigma-scaled values. It is NOT GIFT-Eval's WQL (no
division by sum |y|). Per task and seed: mean over the window's targets, then mean over windows. The secondary metric is the squared error of the median (q_0.5),
aggregated the same way. Missing regular targets (NaN) are left out; a window without any target is
left out.

Composites (lower is better): s_k = WQL_k / reference_k; R and I are geometric means of s_k over the
regular and irregular tasks, bridge tasks counted in both; C = sqrt(R * I); final = C_hidden^0.7 *
C_public^0.3. A failed task scores 2 x the constant forecast's WQL.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
from scipy.stats import norm

from . import store
from .api import QUANTILE_LEVELS

LEVELS = np.asarray(QUANTILE_LEVELS, np.float64)
MEDIAN = int(np.argmin(np.abs(LEVELS - 0.5)))
MAX_PATCHED_SHARE = 0.01  # non-finite windows patched with the constant forecast up to this share
CLIP = 1e6  # |q| > 1e6 sigma is clipped and flagged
FAIL_FACTOR = 2.0
FINAL_WEIGHTS = (0.7, 0.3)  # hidden, public
REF_KINDS = ("sota", "const")
CHUNK_TARGETS = 1 << 21


class ScoreError(ValueError):
    """The prediction file cannot be scored: the task-seed counts as failed."""


# ---------------------------------------------------------------- per-target loss


def wql(qs, y, levels=LEVELS):
    """2 x mean pinball loss over levels for quantiles qs [Q, M] and targets y [M] -> [M].

    Our own code."""
    levels = np.asarray(levels, np.float64)
    d = np.asarray(y)[None] - np.asarray(qs)
    return 2 * np.mean(np.maximum(levels[:, None] * d, (levels[:, None] - 1) * d), axis=0)


def _wql_rows(q, y):
    """Per-target WQL for q [M, Q] and y [M] (targets on rows)."""
    d = y[:, None] - q
    return 2 * np.maximum(LEVELS * d, (LEVELS - 1) * d).mean(-1)


# ---------------------------------------------------------------- task targets in z-units


def _layout(task_dir) -> dict:
    """Test targets in z-units, flattened in canonical target order, with window offsets.

    Regular: [N, H, C] row-major; irregular: the q_* order of test_ctx."""
    handle = store.read_handle(task_dir)
    spec = store.read_spec(task_dir)
    stats = store.read_stats(task_dir)
    mean, std = stats["mean"].astype(np.float64), stats["std"].astype(np.float64)
    ctx = store.read_split(task_dir, "test_ctx")
    tgt = store.read_split(task_dir, "test_targets")
    if spec.regime == "regular":
        y = tgt["y"].astype(np.float64)
        N, H, C = y.shape
        yz = ((y - mean) / std).reshape(-1)
        chan = np.tile(np.arange(C), N * H)
        off = np.arange(N + 1, dtype=np.int64) * H * C
        shape = (N, H, C)
    else:
        q_c = ctx["q_c"].astype(np.int64)
        off = ctx["q_off"].astype(np.int64)
        if not np.array_equal(off, tgt["q_off"]):
            raise ScoreError("test_targets q_off differs from test_ctx q_off")
        yz = (tgt["target"].astype(np.float64) - mean[q_c]) / std[q_c]
        chan = q_c
        shape = (int(off[-1]),)
    return {"handle": handle, "spec": spec, "mean": mean, "std": std, "ctx": ctx, "yz": yz,
            "chan": chan, "off": off, "shape": shape, "n_windows": len(off) - 1}


# ---------------------------------------------------------------- constant forecast (prob_constant)


def _last_mean_std_regular(x, mean, std):
    """Last value and mean on dense contexts x [N, L, C] (raw, NaN = missing)."""
    L = x.shape[1]
    fin = np.isfinite(x)
    cnt = fin.sum(1)  # [N, C]
    # last finite value per (window, channel); train mean when the channel has none
    idx = np.where(fin, np.arange(L)[None, :, None], -1).max(1)
    last = np.take_along_axis(np.nan_to_num(x, nan=0.0), np.maximum(idx, 0)[:, None, :], 1)[:, 0]
    last = np.where(cnt > 0, last.astype(np.float64), mean[None])
    xv = np.where(fin, x, 0.0).astype(np.float64)
    m = np.where(cnt > 0, xv.sum(1) / np.maximum(cnt, 1), mean[None])
    sq = (xv**2).sum(1) / np.maximum(cnt, 1)
    s = np.sqrt(np.maximum(sq - m**2, 0))
    s = np.where(cnt > 1, s, std[None])
    return last, m, np.maximum(s, 1e-3 * std[None])


def _last_std_irregular(ctx, n_windows, C, mean, std):
    """Per-window last value and context std per channel ([N, C]): the context is
    taken in time order, the last write per channel wins."""
    last = np.repeat(mean[None], n_windows, 0)
    sd = np.repeat(std[None], n_windows, 0)
    co = ctx["ctx_off"]
    for i in range(n_windows):
        t = ctx["ctx_t"][co[i]:co[i + 1]]
        c = ctx["ctx_c"][co[i]:co[i + 1]].astype(np.int64)
        v = ctx["ctx_v"][co[i]:co[i + 1]]
        o = np.argsort(t, kind="stable")
        c, v = c[o], v[o]
        if len(c):
            last[i, c] = v
        cnt = np.bincount(c, minlength=C)
        m = np.where(cnt > 0, np.bincount(c, v, C) / np.maximum(cnt, 1), mean)
        sq = np.bincount(c, v.astype(np.float64) ** 2, C) / np.maximum(cnt, 1)
        s = np.sqrt(np.maximum(sq - m**2, 0))
        sd[i] = np.maximum(np.where(cnt > 1, s, std), 1e-3 * std)
    return last, sd


def constant_quantiles(task_dir, _lay: dict | None = None) -> np.ndarray:
    """prob_constant quantiles N(last value, context std) in z-units, flat [N_targets, Q] in canonical
    target order."""
    lay = _lay or _layout(task_dir)
    mean, std, ctx = lay["mean"], lay["std"], lay["ctx"]
    zq = norm.ppf(LEVELS)
    if lay["spec"].regime == "regular":
        _, H, _ = lay["shape"]
        last, _, s = _last_mean_std_regular(ctx["x"], mean, std)
        mu = np.repeat(last[:, None], H, 1).reshape(-1)  # [N*H*C]
        sg = np.repeat(s[:, None], H, 1).reshape(-1)
        chan = lay["chan"]
    else:
        C = len(mean)
        last, s = _last_std_irregular(ctx, lay["n_windows"], C, mean, std)
        win = np.repeat(np.arange(lay["n_windows"]), np.diff(lay["off"]))
        chan = lay["chan"]
        mu, sg = last[win, chan], s[win, chan]
    q_raw = mu[:, None] + zq[None] * sg[:, None]
    return (q_raw - mean[chan][:, None]) / std[chan][:, None]


def const_forecast_wql(task_dir) -> float:
    """WQL of prob_constant on the task's test windows (the 'const' reference)."""
    lay = _layout(task_dir)
    return _score_arrays(constant_quantiles(task_dir, lay), lay)["wql"]


# ---------------------------------------------------------------- scoring a prediction file


def _score_arrays(q: np.ndarray, lay: dict) -> dict:
    """WQL and median MSE per window then over windows, for sorted finite q [N_targets, Q] (z)."""
    yz, off = lay["yz"], lay["off"]
    N = lay["n_windows"]
    w_sum = np.zeros(N)
    m_sum = np.zeros(N)
    cnt = np.zeros(N)
    win_of = np.repeat(np.arange(N), np.diff(off))
    for a in range(0, len(yz), CHUNK_TARGETS):
        b = min(a + CHUNK_TARGETS, len(yz))
        y, qq, w = yz[a:b], q[a:b].astype(np.float64), win_of[a:b]
        ok = np.isfinite(y)
        y0 = np.where(ok, y, 0.0)
        lw = np.where(ok, _wql_rows(qq, y0), 0.0)
        le = np.where(ok, (qq[:, MEDIAN] - y0) ** 2, 0.0)
        w_sum += np.bincount(w, lw, N)
        m_sum += np.bincount(w, le, N)
        cnt += np.bincount(w, ok.astype(np.float64), N)
    keep = cnt > 0
    if not keep.any():
        raise ScoreError("no finite test target")
    return {"wql": float(np.mean(w_sum[keep] / cnt[keep])),
            "mse": float(np.mean(m_sum[keep] / cnt[keep])),
            "n_windows": int(keep.sum())}


def load_checked_pred(task_dir, pred_path, _lay: dict | None = None) -> tuple[np.ndarray, dict]:
    """Validated, flat [N_targets, Q] float64 quantiles in z-units, plus diagnostics.

    Raises ScoreError on: missing file, wrong levels, wrong shape, window hash mismatch, or
    non-finite values in more than 1% of windows. Up to 1% of windows with non-finite values are
    replaced by the constant forecast. Values beyond +-1e6 sigma are clipped."""
    lay = _lay or _layout(task_dir)
    p = Path(pred_path)
    if not p.is_file():
        raise ScoreError(f"missing prediction file {p}")
    try:
        pred = store.read_pred(p)
    except Exception as e:
        raise ScoreError(f"unreadable prediction file: {type(e).__name__}: {e}") from e
    for k in ("quantiles", "levels", "window_hash"):
        if k not in pred:
            raise ScoreError(f"prediction file lacks {k!r}")
    lv = np.asarray(pred["levels"], np.float64).reshape(-1)
    if lv.shape != LEVELS.shape or not np.allclose(lv, LEVELS, atol=1e-6):
        raise ScoreError(f"levels {lv.tolist()} differ from {LEVELS.tolist()}")
    want = lay["handle"].get("window_hash")
    if pred["window_hash"] != want:
        raise ScoreError(f"window_hash {pred['window_hash'][:12]}... differs from the task's {str(want)[:12]}...")
    if store.window_hash(lay["ctx"]) != want:
        raise ScoreError("task directory changed: test_ctx hash differs from handle.json")
    q = np.asarray(pred["quantiles"])
    if not np.issubdtype(q.dtype, np.floating):
        raise ScoreError(f"quantiles dtype {q.dtype} is not floating")
    n_t, Q = int(lay["off"][-1]), len(LEVELS)
    if q.shape not in {(n_t, Q), (*lay["shape"], Q)}:
        raise ScoreError(f"quantiles shape {q.shape}, expected {(n_t, Q)} or {(*lay['shape'], Q)}")
    q = q.reshape(n_t, Q).astype(np.float64)
    bad_t = ~np.isfinite(q).all(1)
    patched = 0
    if bad_t.any():
        win_of = np.repeat(np.arange(lay["n_windows"]), np.diff(lay["off"]))
        bad_w = np.unique(win_of[bad_t])
        if len(bad_w) > MAX_PATCHED_SHARE * lay["n_windows"]:
            raise ScoreError(f"non-finite predictions in {len(bad_w)} of {lay['n_windows']} windows (> 1%)")
        rows = np.isin(win_of, bad_w)
        q[rows] = constant_quantiles(task_dir, lay)[rows]
        patched = len(bad_w)
    clipped = int((np.abs(q) > CLIP).sum())
    if clipped:
        q = np.clip(q, -CLIP, CLIP)
    crossing = float((np.diff(q, axis=1) < 0).any(1).mean()) if n_t else 0.0
    q = np.sort(q, axis=1)  # monotone rearrangement: never increases the pinball loss
    return q, {"patched_windows": patched, "clipped_values": clipped, "crossing_share": crossing}


def score_task(task_dir, pred_path) -> dict:
    """Score one prediction file: dict(wql, mse, crossing_share, n_windows, patched_windows,
    clipped_values). Raises ScoreError when the task-seed is failed."""
    lay = _layout(task_dir)
    q, diag = load_checked_pred(task_dir, pred_path, lay)
    return {**_score_arrays(q, lay), **diag}


# ---------------------------------------------------------------- composites


def _gmean(x) -> float:
    x = list(x)
    if not x or any(v is None or not np.isfinite(v) or v <= 0 for v in x):
        return float("nan")
    return float(math.exp(sum(math.log(v) for v in x) / len(x)))


def task_wql(row: dict, ref: dict) -> float:
    """A task's WQL, or 2 x the constant forecast's WQL when the task failed."""
    w = row.get("wql_mean")
    if w is None or not np.isfinite(w):
        return FAIL_FACTOR * float(ref["const"])
    return float(w)


_LTSF_GRID_ID = re.compile(r"^(ltsf_[a-z0-9]+)_\d+_\d+$")


def task_group(task_id: str) -> str:
    """The dataset a task belongs to: tasks of one dataset (lookback x horizon combinations, split variants)
    are averaged together first, so every dataset weighs the same in R and I.
    `ltsf_etth1_336_720` -> `ltsf_etth1`; `ltsf/<dataset>/192-336` -> `ltsf/<dataset>`; otherwise the id itself.
    The leaderboard applies the same rule."""
    m = _LTSF_GRID_ID.match(task_id)
    if m:
        return m.group(1)
    parts = task_id.split("/")
    return "/".join(parts[:-1]) if len(parts) >= 3 else task_id


def grouped_gmean(pairs) -> float:
    """Geometric mean over datasets of the geometric mean over each dataset's tasks; pairs = (task_id, ratio)."""
    groups: dict[str, list[float]] = {}
    for task_id, v in pairs:
        groups.setdefault(task_group(task_id), []).append(v)
    if not groups:
        return float("nan")
    return _gmean([_gmean(vs) for vs in groups.values()])


def aggregate(task_rows: list[dict], refs: dict) -> dict:
    """R, I and C against each reference kind ("sota", "const").

    task_rows: dict(task_id, regime, bridge, wql_mean or None if failed); refs: task_id ->
    {"sota": wql, "const": wql}. Bridge tasks count in both R and I. Tasks of one dataset are averaged
    first (`task_group`), then the datasets. A reference kind missing on
    some task gives NaN for that kind. Also returns the per-task ratios as s_<kind>."""
    out: dict = {}
    for kind in REF_KINDS:
        s, reg, irr = {}, [], []
        for r in task_rows:
            ref = refs[r["task_id"]]
            denom = ref.get(kind)
            v = task_wql(r, ref) / denom if denom else float("nan")
            s[r["task_id"]] = v
            if r["regime"] == "regular" or r.get("bridge"):
                reg.append((r["task_id"], v))
            if r["regime"] == "irregular" or r.get("bridge"):
                irr.append((r["task_id"], v))
        R, I = grouped_gmean(reg), grouped_gmean(irr)
        out[f"R_{kind}"], out[f"I_{kind}"] = R, I
        out[f"C_{kind}"] = math.sqrt(R * I) if np.isfinite(R) and np.isfinite(I) else float("nan")
        out[f"s_{kind}"] = s
    return out


def final_score(C_hidden: float, C_public: float) -> float:
    """C_hidden^0.7 * C_public^0.3 (reference-invariant)."""
    wh, wp = FINAL_WEIGHTS
    return float(C_hidden**wh * C_public**wp)


def final_score_arithmetic(C_hidden: float, C_public: float) -> float:
    """The rejected 0.7 * C_h + 0.3 * C_p, kept only to show in the tests why the geometric mix is used."""
    wh, wp = FINAL_WEIGHTS
    return wh * C_hidden + wp * C_public


# ---------------------------------------------------------------- ties


def seed_noise(log_c_per_seed) -> tuple[float, float]:
    """(mean log C, standard error) over seeds; the standard error is 0 with one seed."""
    x = np.asarray(log_c_per_seed, np.float64)
    se = float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else 0.0
    return float(x.mean()), se


def tied(a, b) -> bool:
    """Two teams are tied when |log C_a - log C_b| < sqrt(se_a^2 + se_b^2) (per-seed log C lists)."""
    ma, sa = seed_noise(a)
    mb, sb = seed_noise(b)
    return abs(ma - mb) < math.sqrt(sa**2 + sb**2)


def rank_with_ties(entries: list[dict]) -> list[dict]:
    """Rank teams by mean log C (lower first). Consecutive teams within seed noise form a tie group,
    which shares its best rank and is ordered by ms_per_window, then params (efficiency
    only breaks ties). entries: dict(team, log_c (list per seed), ms_per_window, params).
    Returns the entries in board order with rank, tie_group and position added."""
    es = sorted(entries, key=lambda e: seed_noise(e["log_c"])[0])
    groups: list[list[dict]] = []
    for e in es:
        if groups and tied(groups[-1][-1]["log_c"], e["log_c"]):
            groups[-1].append(e)
        else:
            groups.append([e])
    out, pos = [], 0
    for g_i, g in enumerate(groups):
        rank = pos + 1
        g = sorted(g, key=lambda e: (e.get("ms_per_window", math.inf), e.get("params", math.inf))) if len(g) > 1 else g
        for e in g:
            pos += 1
            out.append({**e, "rank": rank, "tie_group": g_i, "position": pos, "tied": len(g) > 1})
    return out
