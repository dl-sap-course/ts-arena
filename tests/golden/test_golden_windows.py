"""Golden window tests: rebuilding a public task from the original files
gives exactly the windows of tests/data/window_hashes.json, and a deliberate change to a protocol
(split shifted by one window or record, test stride, bridge seed) changes the hash.

The hashes were exported by the course team from independently built and cross-checked tasks.

Raw data: $TSARENA_RAW, else $TSARENA_DATA, else ~/.cache/tsarena/raw (the `tsarena fetch`
default); the tests skip when the needed files are missing. The always-on set uses the small
tasks (about 2 s each); TSARENA_GOLDEN_FULL=1 rebuilds all seven.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from tsarena import store
from tsarena.tasks import bridge, ltsf, p3, registry
from tsarena.tasks.windows import irregular_splits

GOLDEN = json.loads((Path(__file__).parents[1] / "data" / "window_hashes.json").read_text())["tasks"]
FAST = ["p3_ushcn", "p3_activity", "ltsf_etth1_96_96", "bridge_etth2"]
FULL = os.environ.get("TSARENA_GOLDEN_FULL") == "1"
NEEDS = {"physionet2012": "set-a.tar.gz", "ushcn": "small_chunked_sporadic.csv",
         "human_activity": "localization_person_activity.zip", "ett": "ETTh1.csv", "weather": "mpi_roof_2020a.zip"}


def _raw_dir() -> Path:
    for env in ("TSARENA_RAW", "TSARENA_DATA"):
        if os.environ.get(env):
            return Path(os.environ[env])
    return Path.home() / ".cache" / "tsarena" / "raw"


def _need(task_id) -> Path:
    raw = _raw_dir()
    src = registry.PUBLIC_TASKS[task_id]["source"]
    if not (raw / src / NEEDS[src]).exists():
        pytest.skip(f"raw data for {task_id} not found under {raw} (set TSARENA_RAW)")
    return raw


def _hashes(task_dir) -> dict:
    d = Path(task_dir)
    splits = {s: store.read_split(d, s) for s in store.SPLITS}
    h, spec = store.read_handle(d), store.read_spec(d)
    return {"window_hash": store.window_hash(splits["test_ctx"]),
            "split_hashes": {s: store.window_hash(v) for s, v in splits.items()},
            "n_windows": h["n_windows"], "n_channels": spec.n_channels, "test_stride": h.get("test_stride"),
            "stats_sha256": store.window_hash(store.read_stats(d))}


def test_golden_file_covers_public_tasks():
    assert set(GOLDEN) == set(registry.PUBLIC_TASKS)
    for t, g in GOLDEN.items():
        assert g["window_hash"] == g["split_hashes"]["test_ctx"], t
        assert len(g["window_hash"]) == 64


@pytest.mark.parametrize("task_id", [t for t in registry.PUBLIC_TASKS if t in FAST or FULL])
def test_rebuild_matches_golden(task_id, tmp_path):
    raw = _need(task_id)
    d = registry.build(task_id, raw, tmp_path)
    got, want = _hashes(d), GOLDEN[task_id]
    assert got["n_windows"] == want["n_windows"]
    assert got["n_channels"] == want["n_channels"] and got["test_stride"] == want["test_stride"]
    assert got["split_hashes"] == want["split_hashes"]
    assert got["window_hash"] == want["window_hash"] == store.read_handle(d)["window_hash"]
    assert got["stats_sha256"] == want["stats_sha256"]


# ---------------------------------------------------------------- deliberate mutations (one per family)


def test_mutation_p3_split_shift_changes_hash():
    """USHCN: moving one record from test to validation (the split shifted by one window) changes
    the test hash; the unmutated windows reproduce the golden hash."""
    raw = _need("p3_ushcn")
    win, *_ = p3.ushcn(raw / "ushcn")
    ok = irregular_splits(win)
    assert store.window_hash(ok["test_ctx"]) == GOLDEN["p3_ushcn"]["window_hash"]
    shifted = {"train": win["train"], "val": win["val"] + win["test"][:1], "test": win["test"][1:]}
    bad = irregular_splits(shifted)
    assert store.window_hash(bad["test_ctx"]) != GOLDEN["p3_ushcn"]["window_hash"]
    assert store.window_hash(bad["val"]) != GOLDEN["p3_ushcn"]["split_hashes"]["val"]


def test_mutation_p3_obs_time_offset_changes_hash():
    """USHCN: dropping the 0.5 offset of the observation cut-off (seq_len - 0.5) changes the hash."""
    raw = _need("p3_ushcn")
    win, *_ = p3.ushcn(raw / "ushcn", seq_len=150.5)
    assert store.window_hash(irregular_splits(win)["test_ctx"]) != GOLDEN["p3_ushcn"]["window_hash"]


def _ltsf_parts(raw, name="ETTh1"):
    x, _ = ltsf.ltsf_frame(name, raw)
    return x, ltsf.segments(x, ltsf.LTSF[name][1], registry.PUBLIC_TASKS["ltsf_etth1_96_96"]["L"])


def test_mutation_ltsf_stride_and_split_change_hash():
    raw = _need("ltsf_etth1_96_96")
    x, seg = _ltsf_parts(raw)
    info = registry.PUBLIC_TASKS["ltsf_etth1_96_96"]
    L, H, k = info["L"], info["H"], registry.TEST_STRIDE
    want = GOLDEN["ltsf_etth1_96_96"]["window_hash"]
    assert store.window_hash(ltsf.regular_splits(x, seg, L, H, k)["test_ctx"]) == want
    assert store.window_hash(ltsf.regular_splits(x, seg, L, H, k - 1)["test_ctx"]) != want
    shifted = {s: (a + 1, b + 1) if s == "test" else (a, b) for s, (a, b) in seg.items()}
    assert store.window_hash(ltsf.regular_splits(x, shifted, L, H, k)["test_ctx"]) != want


def test_mutation_bridge_seed_changes_hash():
    raw = _need("bridge_etth2")
    x, _ = ltsf.ltsf_frame("ETTh2", raw)
    seg = ltsf.segments(x, ltsf.LTSF["ETTh2"][1], registry.BRIDGE_L)
    a, b = seg["test"]
    L, H, k = registry.BRIDGE_L, registry.BRIDGE_H, registry.TEST_STRIDE

    def test_hash(seed):
        w = bridge.bridge_windows(x[a:b], L, H, k, 2, seed=seed)
        return store.window_hash(irregular_splits({"train": w[:1], "val": w[:1], "test": w})["test_ctx"])

    want = GOLDEN["bridge_etth2"]["window_hash"]
    assert test_hash(bridge.BRIDGE_SEED) == want
    assert test_hash(bridge.BRIDGE_SEED + 1) != want


def test_window_hash_sensitive_to_one_value():
    """Data-free: a single changed float32 value, dtype or key changes the hash."""
    rng = np.random.default_rng(0)
    d = {"x": rng.standard_normal((4, 8, 3)).astype(np.float32)}
    h = store.window_hash(d)
    e = {"x": d["x"].copy()}
    e["x"][3, 7, 2] = np.nextafter(e["x"][3, 7, 2], np.float32(np.inf))
    assert store.window_hash(e) != h
    assert store.window_hash({"x": d["x"].astype(np.float64)}) != h
    assert store.window_hash({"y": d["x"]}) != h
