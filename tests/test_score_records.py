"""Run records: write-once manifest and status, append-only cells and invalidations."""

import json

import pytest

from tsarena import records


@pytest.fixture(autouse=True)
def _no_disk_guard(monkeypatch):
    monkeypatch.setenv("ARENA_MIN_FREE_GB", "0")


def test_run_lifecycle_and_immutability(tmp_path):
    git = {"commit": "abcdef1234567", "dirty": False, "tag": "submit-w01"}
    with records.Run(tmp_path, "public", "eval", script="score", git=git, image_id="sha256:img",
                     config={"seeds": [0, 1]}) as run:
        run.add({"task": "t1", "submission": "s1", "seed": 0, "wql": 0.5})
        snap = records.snapshot(tmp_path)
        run.add({"task": "t1", "submission": "s1", "seed": 1, "wql": 0.6})
    assert records.RUN_ID_RE.match(run.id)
    man = json.loads((run.path / "manifest.json").read_text())
    assert man["image_id"] == "sha256:img" and man["commit"] == git["commit"] and man["tag"] == "submit-w01"
    st = json.loads((run.path / "status.json").read_text())
    assert st["status"] == "complete" and st["cells_new"] == 2
    assert records.check_growth(tmp_path, snap) == []  # cells only grew, status is a new file
    cs = records.cells(tmp_path)
    assert len(cs) == 2 and all(c["image_id"] == "sha256:img" for c in cs)
    with pytest.raises(FileExistsError):
        run.close("complete")  # status is write-once (file already closed and exists)


def test_modification_detected(tmp_path):
    with records.Run(tmp_path, "public", git=None) as run:
        run.add({"task": "t", "seed": 0, "wql": 1.0})
    snap = records.snapshot(tmp_path)
    cells = run.path / "cells.jsonl"
    cells.write_text(cells.read_text().replace("1.0", "0.1"))
    assert any("modified" in e for e in records.check_growth(tmp_path, snap))
    (run.path / "manifest.json").unlink()
    assert any("deleted" in e for e in records.check_growth(tmp_path, snap))


def test_failed_status_and_invalidation(tmp_path):
    with pytest.raises(RuntimeError), records.Run(tmp_path, "public") as run:
        run.add({"task": "t", "seed": 0, "wql": 1.0})
        raise RuntimeError("boom")
    assert json.loads((run.path / "status.json").read_text())["status"] == "failed"
    snap = records.snapshot(tmp_path)
    records.invalidate(tmp_path, "public", run.id, "bad windows", cells={"task": "t"})
    records.invalidate(tmp_path, "public", run.id, "second note")
    assert records.check_growth(tmp_path, snap) == []
    assert records.cells(tmp_path, valid_only=True) == []
    with pytest.raises(ValueError):
        records.invalidate(tmp_path, "public", "nope", "x")


def test_close_open(tmp_path):
    run = records.Run(tmp_path, "public")
    run.add({"task": "t", "seed": 0})
    run._f.close()
    m = json.loads((run.path / "manifest.json").read_text())
    assert m["pid"]  # our own pid: close_open allows it
    records.close_open(run.path, "process died")
    assert json.loads((run.path / "status.json").read_text())["status"] == "interrupted"
    with pytest.raises(ValueError):
        records.close_open(run.path, "again")
