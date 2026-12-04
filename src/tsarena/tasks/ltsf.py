"""Regular long-horizon forecasting (Time-Series-Library protocol, MIT; features M).

Our own code. Splits and train-only
standardization follow TSL's data_loader; values stay raw and the loop z-scores them with the
train statistics. Train and validation keep every stride-1 window; test windows start every
`test_stride` steps.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np

# name -> (raw file(s) under raw_dir, splitter)
LTSF = {
    "ETTh1": ("ett/ETTh1.csv", "ett_h"),
    "ETTh2": ("ett/ETTh2.csv", "ett_h"),
    "ETTm1": ("ett/ETTm1.csv", "ett_m"),
    "weather": ("weather", "custom"),
}


def ltsf_borders(n: int, splitter: str, seq_len: int) -> tuple[list[int], list[int]]:
    """Split borders exactly as Time-Series-Library's data_loader (border1s, border2s)."""
    if splitter in ("ett_h", "ett_m"):
        u = 30 * 24 * (4 if splitter == "ett_m" else 1)
        return [0, 12 * u - seq_len, 12 * u + 4 * u - seq_len], [12 * u, 16 * u, 20 * u]
    n_train, n_test = int(n * 0.7), int(n * 0.2)
    n_val = n - n_train - n_test
    return [0, n_train - seq_len, n - n_test - seq_len], [n_train, n_train + n_val, n]


def _ordered(df) -> np.ndarray:
    """[T, C] float32 in TSL column order (all but `date`, target `OT` last)."""
    cols = [c for c in df.columns if c not in ("date", "OT")] + ["OT"]
    return df[cols].to_numpy(np.float32), cols


def weather_frame(raw: Path):
    """MPI-BGC roof weather station 2020 (mpi_roof_2020a.zip + mpi_roof_2020b.zip, concatenated),
    `Date Time` -> `date`, `CO2 (ppm)` -> `OT`; equals TSL weather.csv value for value (including
    the -9999 sentinels, which are kept). Falls back to a TSL weather.csv if the zips are absent."""
    import pandas as pd

    raw = Path(raw)
    zips = [raw / "mpi_roof_2020a.zip", raw / "mpi_roof_2020b.zip"]
    if all(z.exists() for z in zips):
        parts = []
        for z in zips:
            with zipfile.ZipFile(z) as zf:
                name = next(n for n in zf.namelist() if n.endswith(".csv"))
                parts.append(pd.read_csv(io.BytesIO(zf.read(name)), encoding="latin-1", skipinitialspace=True))
        df = pd.concat(parts, ignore_index=True)
        df = df.rename(columns={"Date Time": "date", "CO2 (ppm)": "OT"})
    elif (raw / "weather.csv").exists():
        df = pd.read_csv(raw / "weather.csv", encoding="latin-1")
    else:
        raise FileNotFoundError(f"no mpi_roof_2020a/b.zip or weather.csv in {raw}")
    return _ordered(df)


def ltsf_frame(name: str, raw_dir: Path):
    import pandas as pd

    rel = LTSF[name][0]
    if name == "weather":
        return weather_frame(Path(raw_dir) / rel)
    return _ordered(pd.read_csv(Path(raw_dir) / rel))


def segments(x: np.ndarray, splitter: str, seq_len: int) -> dict:
    b1, b2 = ltsf_borders(len(x), splitter, seq_len)
    return {s: (b1[k], b2[k]) for k, s in enumerate(("train", "val", "test"))}


def regular_splits(x: np.ndarray, seg: dict, L: int, H: int, test_stride: int) -> dict:
    """Store splits for a dense [T, C] series (NaN = missing)."""
    out = {}
    for s in ("train", "val"):
        a, b = seg[s]
        v = x[a:b]
        out[s] = {"values": v.astype(np.float32), "starts": np.arange(0, len(v) - L - H + 1, dtype=np.int64)}
    a, b = seg["test"]
    te = x[a:b]
    st = np.arange(0, len(te) - L - H + 1, test_stride, dtype=np.int64)
    out["test_ctx"] = {"x": np.stack([te[s:s + L] for s in st]).astype(np.float32)}
    out["test_targets"] = {"y": np.stack([te[s + L:s + L + H] for s in st]).astype(np.float32)}
    out["_test_starts"] = st
    return out
