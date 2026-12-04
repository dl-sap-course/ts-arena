"""Unit tests for the public task builders on small synthetic inputs (no data needed)."""

import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from tsarena import store
from tsarena.tasks import bridge, fetch, ltsf, p3
from tsarena.tasks.obsset import Series
from tsarena.tasks.windows import Window, channel_stats, irregular_splits, pack


def test_channel_stats_near_constant_and_two_pass():
    rng = np.random.default_rng(0)
    t = np.arange(200.0)
    c = np.r_[np.zeros(100, int), np.ones(100, int)]
    v = np.r_[rng.normal(5, 2, 100), np.full(100, 1e6)]
    st = channel_stats([Series(t, c, v)], 3)
    assert abs(st["mean"][0] - v[:100].astype(np.float32).mean()) < 1e-5  # values stored as float32
    assert st["std"][1] == 1.0 and st["near_constant"][1]  # constant channel
    assert st["count"][2] == 0 and st["std"][2] == 1.0  # unobserved channel


def test_pack_relative_times_and_offsets():
    w1 = Window(Series([0.1, 0.2], [0, 1], [1.0, 2.0]), np.array([0.5]), np.array([1]), np.array([3.0], np.float32), 0.0, 0.4)
    w2 = Window(Series([], [], []), np.array([0.6, 0.7]), np.array([0, 0]), np.array([4.0, 5.0], np.float32), 0.0, 0.4)
    d = pack([w1, w2])
    assert d["ctx_off"].tolist() == [0, 2, 2] and d["q_off"].tolist() == [0, 1, 3]
    assert np.all(d["ctx_t"] < 0) and np.all(d["q_t"] >= 0)
    assert d["ctx_c"].dtype == np.int64 and d["q_t"].dtype == np.float32
    s = irregular_splits({"train": [w1], "val": [w2], "test": [w1, w2]})
    assert "target" not in s["test_ctx"] and s["test_targets"]["target"].tolist() == [3.0, 4.0, 5.0]


def test_ltsf_borders_match_tsl():
    b1, b2 = ltsf.ltsf_borders(17420, "ett_h", 96)
    assert b1 == [0, 8640 - 96, 11520 - 96] and b2 == [8640, 11520, 14400]
    b1, b2 = ltsf.ltsf_borders(52696, "custom", 96)
    assert b2 == [36887, 36887 + 5270, 52696] and b1[2] == 52696 - 10539 - 96


def test_regular_splits_stride():
    x = np.arange(300 * 2, dtype=np.float32).reshape(300, 2)
    seg = {"train": (0, 150), "val": (100, 200), "test": (150, 300)}
    s = ltsf.regular_splits(x, seg, 16, 8, 8)
    assert len(s["train"]["starts"]) == 150 - 24 + 1
    st = s["_test_starts"]
    assert st[1] - st[0] == 8 and len(st) == len(range(0, 150 - 24 + 1, 8))
    j = 3
    assert np.array_equal(s["test_ctx"]["x"][j], x[150 + st[j]:150 + st[j] + 16])
    assert np.array_equal(s["test_targets"]["y"][j], x[150 + st[j] + 16:150 + st[j] + 24])


def test_bridge_deterministic_and_rate():
    x = np.random.default_rng(1).standard_normal((400, 7)).astype(np.float32)
    a = pack(bridge.bridge_windows(x, 96, 24, 8, 2))
    b = pack(bridge.bridge_windows(x, 96, 24, 8, 2))
    assert store.window_hash(a) == store.window_hash(b)
    c = pack(bridge.bridge_windows(x, 96, 24, 8, 2, seed=1))
    assert store.window_hash(a) != store.window_hash(c)
    share = np.diff(a["ctx_off"]) / (96 * 7)
    assert 0.3 < share.mean() < 0.7
    assert a["ctx_t"].min() >= -96 and a["ctx_t"].max() <= -1
    assert np.array_equal(np.diff(a["q_off"]), np.full(len(a["q_off"]) - 1, 24 * 7))
    # values are the dense series at the observed grid points
    w = bridge.bridge_windows(x, 96, 24, 8, 2)[0]
    i = (w.ctx.t + 96).astype(int)
    assert np.allclose(w.ctx.v, x[i, w.ctx.c])


def test_physionet_record_parser_defects():
    lines = ["Time,Parameter,Value", "00:00,RecordID,1", "00:00,Age,50", "00:05,HR,80", "00:30,HR,90",
             "01:10,HR,100", "01:20,HR,110", "02:00,HR,120"]
    rid, hours, vals = p3.physionet_record(lines)
    hr = p3.PHYSIONET_VARS.index("HR")
    assert rid == 1 and hours.tolist() == [0.0, 1.0]
    assert vals[0, hr] == 85.0  # hour 0 averaged
    assert vals[1, hr] == 110.0  # first value of hour 1 dropped (defect 1); hour 2 never written


def test_ushcn_synthetic(tmp_path):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(40):
        for t in np.sort(rng.uniform(0, 200, 30)):
            m = rng.random(5) < 0.5
            rows.append([float(i), t, *rng.standard_normal(5) * m, *m.astype(float)])
    cols = ["ID", "Time", *[f"Value_{k}" for k in range(5)], *[f"Mask_{k}" for k in range(5)]]
    pd.DataFrame(rows, columns=cols).to_csv(tmp_path / "small_chunked_sporadic.csv", index=False)
    win, C, _, _ = p3.ushcn(tmp_path)
    assert C == 5 and sum(len(v) for v in win.values()) == 40
    for w in win["test"]:
        assert np.all(w.ctx.t < w.t_split) and np.all(w.tq >= w.t_split)


def test_activity_synthetic(tmp_path):
    rng = np.random.default_rng(0)
    lines = []
    for rec in ("A01", "A02"):
        t0 = 633790226051280000
        for k in range(4000):
            tag = p3.ACTIVITY_TAGS[k % 4]
            lines.append(f"{rec},{tag},{t0 + k * 30000},x,{rng.normal()},{rng.normal()},{rng.normal()},walking")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("ConfLongDemo_JSI.txt", "\n".join(lines))
    (tmp_path / "localization_person_activity.zip").write_bytes(buf.getvalue())
    series = p3.activity_series(tmp_path / "localization_person_activity.zip")
    assert len(series) == 2 and series[0].t.max() == pytest.approx(3999 * 3)


def test_fetch_from_dir_and_sha(tmp_path, monkeypatch):
    src = tmp_path / "mirror" / "regular" / "ett"
    src.mkdir(parents=True)
    (src / "ETTh1.csv").write_text("date,OT\n")
    m = {"ett": {**fetch.MANIFEST["ett"], "files": [("ETTh1.csv", "file:///nonexistent", None)]}}
    monkeypatch.setattr(fetch, "MANIFEST", m)
    out = fetch.fetch(["ett"], tmp_path / "raw", from_dir=tmp_path / "mirror")
    assert (out["ett"] / "ETTh1.csv").read_text() == "date,OT\n"
    bad = {"ett": {**m["ett"], "files": [("ETTh1.csv", None, "0" * 64)]}}
    monkeypatch.setattr(fetch, "MANIFEST", bad)
    (out["ett"] / "ETTh1.csv").unlink()
    with pytest.raises(ValueError):
        fetch.fetch(["ett"], tmp_path / "raw", from_dir=tmp_path / "mirror")
    with pytest.raises(KeyError):
        fetch.fetch(["nope"], tmp_path / "raw")


def test_download_path_wired(tmp_path, monkeypatch):
    """The urllib download path, run against a file:// URL (no network)."""
    f = tmp_path / "orig.csv"
    f.write_bytes(b"a,b\n1,2\n")
    sha = fetch.sha256(f)
    m = {"ett": {**fetch.MANIFEST["ett"], "files": [("ETTh1.csv", f.as_uri(), sha)]}}
    monkeypatch.setattr(fetch, "MANIFEST", m)
    out = fetch.fetch(["ett"], tmp_path / "raw")
    assert (out["ett"] / "ETTh1.csv").read_bytes() == b"a,b\n1,2\n"
    m["ett"]["files"] = [("ETTm1.csv", f.as_uri(), "1" * 64)]
    with pytest.raises(ValueError):
        fetch.fetch(["ett"], tmp_path / "raw")
    assert not (tmp_path / "raw" / "ett" / "ETTm1.csv").exists()
    assert not (tmp_path / "raw" / "ett" / "ETTm1.csv.part").exists()


def test_manifest_complete():
    for m in fetch.MANIFEST.values():
        assert m["licence"] and m["licence_url"].startswith("https://")
        for fname, url, sha in m["files"]:
            assert url.startswith("https://") and (sha is None or len(sha) == 64)


def test_build_regular_from_synthetic_ett(tmp_path):
    from tsarena.tasks import registry

    T = 20 * 30 * 24
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.standard_normal((T, 7)), columns=["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"])
    df.insert(0, "date", pd.date_range("2016-07-01", periods=T, freq="h").astype(str))
    (tmp_path / "raw" / "ett").mkdir(parents=True)
    df.to_csv(tmp_path / "raw" / "ett" / "ETTh1.csv", index=False)
    df.to_csv(tmp_path / "raw" / "ett" / "ETTh2.csv", index=False)
    d = registry.build("ltsf_etth1_96_96", tmp_path / "raw", tmp_path / "tasks", budgets={"train_budget_s": 5.0})
    spec = store.read_spec(d)
    assert spec.regime == "regular" and spec.n_channels == 7 and spec.train_budget_s == 5.0
    h = json.loads((d / "handle.json").read_text())
    assert h["n_windows"] == {"train": 8449, "val": 2785, "test": 349} and h["test_stride"] == 8
    assert store.read_split(d, "test_ctx")["x"].shape == (349, 96, 7)
    d = registry.build("bridge_etth2", tmp_path / "raw", tmp_path / "tasks")
    spec = store.read_spec(d)
    assert spec.regime == "irregular" and spec.views == ("obs",) and spec.horizon == 24.0
    assert json.loads((d / "handle.json").read_text())["bridge"] is True
