"""P3 irregular forecasting tasks (the P3 protocol of the MIT-licensed framework credited in DATA_LICENCES.md).

Our own code, reading the original archives directly:
- PhysioNet 2012: set-{a,b,c}.tar.gz (the tar member order defines the record order);
- USHCN: De Brouwer's small_chunked_sporadic.csv (gru_ode_bayes, MIT);
- Human Activity: the UCI #196 zip, processed as Latent-ODE (MIT) and the P3 reference framework do.
Each builder returns (windows {train, val, test}, n_channels, train series, meta).
"""

from __future__ import annotations

import io
import itertools
import tarfile
import zipfile
from pathlib import Path

import numpy as np

from .obsset import Series
from .windows import Window

# tsdm physionet2012 `variables`, in its column order
PHYSIONET_VARS = [
    "pH", "PaCO2", "PaO2", "FiO2", "MechVent", "DiasABP", "HR", "MAP", "SysABP", "Temp", "GCS",
    "Urine", "Weight", "HCT", "BUN", "Creatinine", "Glucose", "HCO3", "Mg", "Platelets", "K", "Na",
    "WBC", "NIDiasABP", "NIMAP", "NISysABP", "RespRate", "ALP", "ALT", "AST", "Bilirubin", "SaO2",
    "Lactate", "Albumin", "TroponinT", "Cholesterol", "TroponinI",
]
_DESCRIPTORS = {"Age", "Gender", "Height", "ICUType", "Weight"}


def _windows(rows, obs_time, steps):
    """rows: per record (id, t [T] float32 sorted, x [T, C] float32, NaN = unobserved). Context =
    rows with t <= obs_time; targets = the observed entries of the next `steps` rows."""
    out = []
    t_split = float(np.nextafter(np.float32(obs_time), np.float32(np.inf)))
    for rid, t, x in rows:
        k = int((t <= np.float32(obs_time)).sum())
        tc, xc = t[:k], x[:k]
        tt, y = t[k:k + steps], x[k:k + steps]
        ti, ci = np.nonzero(np.isfinite(xc))
        ctx = Series(tc[ti].astype(np.float64), ci, xc[ti, ci], sid=str(rid))
        ti, ci = np.nonzero(np.isfinite(y))
        out.append(Window(ctx, tt[ti].astype(np.float64), ci.astype(np.int16), y[ti, ci], 0.0, t_split))
    return out


def _flat(t, x):
    ti, ci = np.nonzero(np.isfinite(x))
    return Series(t[ti].astype(np.float64), ci, x[ti, ci])


def physionet_record(lines):
    """tsdm read_physionet_record, reproduced exactly, including two binning defects: the first
    observation of every new hour is dropped, and the last hour of the stay is never written.
    Returns (record_id, hours [B], values [B, 37])."""
    ix = {v: i for i, v in enumerate(PHYSIONET_VARS)}
    rid, first, prev = None, True, -1
    s = np.full(len(ix), np.nan)
    n = np.zeros(len(ix))
    hours, rows = [], []
    for line in lines[1:]:
        tm, par, val = (x.strip() for x in line.split(","))
        h, m = tm.split(":")
        minutes = int(h) * 60 + int(m)
        if par == "RecordID":
            rid = int(val)
        elif par in _DESCRIPTORS and minutes == 0:
            continue
        else:
            v = float(val)
            if prev == minutes // 60 or first:
                if first:
                    prev = minutes // 60
                if par not in ix:
                    continue
                j = ix[par]
                s[j] = (0.0 if np.isnan(s[j]) else s[j]) + v
                n[j] += 1
                first = False
            else:  # new hour: flush the previous bin; the current value is lost (defect 1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    rows.append(s / n)
                hours.append(prev)
                prev = minutes // 60
                s = np.full(len(ix), np.nan)
                n = np.zeros(len(ix))
    return rid, np.array(hours, np.float64), np.array(rows).reshape(-1, len(ix))  # defect 2


@np.errstate(invalid="ignore", divide="ignore")
def physionet2012(raw: Path, seq_len: float = 36, pred_len: int = 3):
    """P12 "36/3": hourly bins, z-score fit on the full data (P3 protocol property, no epsilon),
    values outside +-5 sigma dropped, time min-max scaled, observe t <= (seq_len - 0.5) / (xmax + 1),
    predict the next pred_len rows; unshuffled 81/9/10 split by record."""
    recs = []
    for s in "abc":
        with tarfile.open(Path(raw) / f"set-{s}.tar.gz") as tar:
            for mem in tar:  # archive order defines the record order
                if mem.isfile() and mem.name.endswith(".txt"):
                    recs.append(physionet_record(tar.extractfile(mem).read().decode().splitlines()))
    allv = np.concatenate([r[2] for r in recs])
    mean, std = np.nanmean(allv, axis=0), np.nanstd(allv, axis=0)
    t_all = np.concatenate([r[1] for r in recs])
    tmin, tmax = np.nanmin(t_all), np.nanmax(t_all)
    obs_time = (seq_len - 0.5) / (tmax + 1)  # divided by xmax + 1 although times use 1 / xmax (as P3)
    z_all = (allv - mean) / std
    keep = ~np.isnan(np.where((-5 < z_all) & (z_all < 5), 1.0, np.nan)).all(0)
    rows = {}
    for rid, t, v in recs:
        z = (v - mean) / std
        z = np.where((-5 < z) & (z < 5), z, np.nan)[:, keep]
        rows[rid] = (((t - tmin) * (1.0 / (tmax - tmin))).astype(np.float32), z.astype(np.float32))
    ids = np.array(list(dict.fromkeys(rid for rid, t, _ in recs if len(t))))
    n_te = int(np.ceil(0.1 * len(ids)))
    tr = ids[: len(ids) - n_te]
    n_va = int(np.ceil(0.1 * len(tr)))
    f = {"train": tr[: len(tr) - n_va], "val": tr[len(tr) - n_va:], "test": ids[len(ids) - n_te:]}
    C = int(keep.sum())
    win = {k: _windows([(i, *rows[int(i)]) for i in f[k]], obs_time, pred_len) for k in f}
    train_series = [_flat(*rows[int(i)]) for i in f["train"]]
    meta = {"protocol": "P3", "time_unit": "hours / max(hours) (min-max scaled)",
            "seq_len": seq_len, "pred_len": pred_len, "obs_time": float(obs_time),
            "channels": [v for v, k in zip(PHYSIONET_VARS, keep) if k],
            "notes": "values z-scored on the full data (P3 protocol); stats are train-split stats of those"}
    return win, C, train_series, meta


def ushcn(raw: Path, seq_len: float = 150, pred_len: int = 3):
    """USHCN "150/3": time / max(Time); observe t <= (seq_len - 0.5) / max(Time), predict the next
    pred_len rows; train_test_split(random_state=1) with test 0.1, then valid 0.1 (tsdm folds, fold 0)."""
    import pandas as pd
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(
        Path(raw) / "small_chunked_sporadic.csv",
        dtype={"ID": "int16", "Time": "float32", **{f"Value_{k}": "float32" for k in range(5)},
               **{f"Mask_{k}": "bool" for k in range(5)}},
    )
    for k in range(5):
        df[f"Value_{k}"] = df[f"Value_{k}"].where(df[f"Mask_{k}"])
    df = df.sort_values(["ID", "Time"])
    t_max = df["Time"].max()
    obs_time = (seq_len - 0.5) / t_max
    df["Time"] = df["Time"] / t_max
    ids = df["ID"].unique()
    vals = df[[f"Value_{k}" for k in range(5)]].to_numpy(np.float32)
    tm = df["Time"].to_numpy(np.float32)
    starts = np.r_[0, np.nonzero(np.diff(df["ID"].to_numpy()))[0] + 1, len(df)]
    rows = {int(df["ID"].iat[a]): (tm[a:b], vals[a:b]) for a, b in itertools.pairwise(starts)}
    # tsdm fold 0: np.random.seed(432) is set but random_state=1 makes the split deterministic
    tr, te = train_test_split(ids, test_size=0.1, random_state=1)
    tr, va = train_test_split(tr, test_size=0.1, random_state=1)
    member = {"train": set(tr.tolist()), "val": set(va.tolist()), "test": set(te.tolist())}
    win = {k: _windows([(i, *rows[int(i)]) for i in ids if i in member[k]], obs_time, pred_len)
           for k in ("train", "val", "test")}
    train_series = [_flat(*rows[int(i)]) for i in tr]
    meta = {"protocol": "P3", "time_unit": "De Brouwer time / max(Time)", "seq_len": seq_len,
            "pred_len": pred_len, "obs_time": float(obs_time),
            "channels": ["SNOW", "SNWD", "PRCP", "TMAX", "TMIN"],
            "notes": "values as in the CSV (z-scored by De Brouwer)"}
    return win, 5, train_series, meta


ACTIVITY_TAGS = ["010-000-024-033", "010-000-030-096", "020-000-033-111", "020-000-032-221"]


def activity_series(zip_path: Path) -> list[Series]:
    """UCI #196 as Latent-ODE and the P3 reference framework process it: time = round((ticks - first tick of the
    record) / 1e4) ms (float64 ticks, as they do), observations of one tag at the same time averaged;
    records in file order; 4 tags x (x, y, z) = 12 channels."""
    import pandas as pd

    with zipfile.ZipFile(zip_path) as z:
        data = z.read("ConfLongDemo_JSI.txt")
    df = pd.read_csv(io.BytesIO(data), header=None, names=["rec", "tag", "ts", "date", "x", "y", "z", "act"])
    tag_ix = {t: i for i, t in enumerate(ACTIVITY_TAGS)}
    out = []
    for rec, g in df.groupby("rec", sort=False):
        ticks = g.ts.to_numpy(np.int64).astype(np.float64)
        t = np.round((ticks - ticks[0]) / 1e4)
        tag = np.array([tag_ix[x] for x in g.tag])
        xyz = g[["x", "y", "z"]].to_numpy(np.float64)
        key = pd.DataFrame({"t": t, "tag": tag})
        m = pd.DataFrame(xyz).groupby([key.t, key.tag], sort=False).mean()
        tt = m.index.get_level_values(0).to_numpy(np.float64)
        base = m.index.get_level_values(1).to_numpy() * 3
        out.append(Series(np.concatenate([tt] * 3), np.concatenate([base, base + 1, base + 2]),
                          m.to_numpy(np.float32).T.reshape(-1), sid=str(rec)))
    return out


def activity(raw: Path, seq_len: int = 3000, pred_len: int = 300):
    """HumanActivity "3000/300": records split unshuffled (train_size 0.9, then 0.9), windows start
    every 4000 ms; context [st, st + seq_len), target [st + seq_len, st + seq_len + pred_len), each
    closed on the right when it reaches int(t_max); windows without targets dropped. Values raw."""
    from sklearn.model_selection import train_test_split

    series = activity_series(Path(raw) / "localization_person_activity.zip")
    idx = np.arange(len(series))
    seen, test = train_test_split(idx, train_size=0.9, shuffle=False)
    train, val = train_test_split(seen, train_size=0.9, shuffle=False)
    win = {}
    for k, ix in {"train": train, "val": val, "test": test}.items():
        win[k] = []
        for i in ix:
            s = series[i]
            t_max = int(s.t.max())
            for st in range(0, t_max - seq_len, 4000):
                ex, ey = st + seq_len, st + seq_len + pred_len
                ctx = s.window(st, ex, closed_right=ex >= t_max)
                tgt = s.window(ex, ey, closed_right=ey >= t_max)
                if len(tgt):
                    win[k].append(Window(ctx, tgt.t, tgt.c, tgt.v, float(st), float(ex)))
    names = [f"{tag}_{ax}" for tag in ["ankle_l", "ankle_r", "chest", "belt"] for ax in "xyz"]
    meta = {"protocol": "P3", "time_unit": "ms", "seq_len": seq_len, "pred_len": pred_len,
            "channels": names, "notes": "unshuffled record split; stride 4000 ms; values raw"}
    return win, 12, [series[i] for i in train], meta
