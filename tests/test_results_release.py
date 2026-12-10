"""Self-reported results: ledger written by `run --local`, `tsarena release`, results-aware `pack`, the shared
checker, and the code hash the board recomputes from the uploaded zip."""

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import pytest
import yaml

from tsarena import cli, store
from tsarena import results as R

KIT = Path(__file__).resolve().parents[1]


@pytest.fixture
def team(tmp_path):
    dst = tmp_path / "team"
    shutil.copytree(KIT / "template", dst, ignore=shutil.ignore_patterns("__pycache__"))
    t = yaml.safe_load((dst / "team.yaml").read_text())
    t["team"], t["members"] = "test-team", ["m-a1b2"]
    (dst / "team.yaml").write_text(yaml.safe_dump(t))
    return dst


@pytest.fixture
def tasks(tmp_path):
    root = tmp_path / "tasks"
    store.make_synthetic_task(root, "ta", "regular", train_budget_s=2.0)
    store.make_synthetic_task(root, "tb", "irregular", train_budget_s=2.0)
    return root


def _release(team, tasks, work, *extra):
    out = team.parent / "sub.zip"
    rc = cli.main(["release", str(team), "--tasks", str(tasks), "--work", str(work), "--only", "ta", "tb",
                   "-o", str(out), *extra])
    return rc, out


def _board_hash(zip_path: Path) -> str:
    """What the board computes from an upload: submission/ and team.yaml only."""
    with zipfile.ZipFile(zip_path) as z:
        files = {n: z.read(n) for n in z.namelist() if n == "team.yaml" or n.startswith("submission/")}
    h = hashlib.sha256()
    for n in sorted(files):
        h.update(n.encode() + b"\0" + hashlib.sha256(files[n]).digest())
    return h.hexdigest()


def test_release_end_to_end(team, tasks, tmp_path):
    work = tmp_path / "work"
    # development runs (--budget) are logged but never released
    assert cli.main(["run", "--local", "--code", str(team), "--tasks", str(tasks), "--work", str(work),
                     "--budget", "1"]) == 0
    led = [json.loads(x) for x in (work / R.LEDGER).read_text().splitlines()]
    assert len(led) == 2 and all(c["budget_override"] for c in led)
    rc, out = _release(team, tasks, work)
    assert rc == 3 and not out.exists()

    # official runs -> release writes results/ and a zip with them
    assert cli.main(["run", "--local", "--code", str(team), "--tasks", str(tasks), "--work", str(work)]) == 0
    rc, out = _release(team, tasks, work)
    assert rc == 0, rc
    obj = json.loads((team / R.RESULTS_FILE).read_text())
    assert obj["format"] == R.FORMAT and obj["complete"] and obj["summary"]["ok"] == 2
    assert R.check_results(obj, code_hash_expected=R.code_hash(team), task_ids=["ta", "tb"], seeds=[0],
                           budgets={"ta": 2.0, "tb": 2.0},
                           fingerprints={t: R.task_fingerprint(tasks / t) for t in ("ta", "tb")}) == []
    with zipfile.ZipFile(out) as z:
        names = set(z.namelist())
    assert {"results/results.json", "results/RESULTS.md", "team.yaml", "submission/model.py"} <= names
    assert _board_hash(out) == obj["code_hash"] == R.code_hash(team)

    # a code change makes the results stale: pack leaves them out, release refuses without new runs
    (team / "submission" / "model.py").write_text((team / "submission" / "model.py").read_text() + "\n# edit\n")
    out2 = tmp_path / "plain.zip"
    assert cli.main(["pack", str(team), "-o", str(out2)]) == 0
    with zipfile.ZipFile(out2) as z:
        assert not any(n.startswith("results/") for n in z.namelist())
    rc, _ = _release(team, tasks, work)
    assert rc == 3
    rc, _ = _release(team, tasks, work, "--partial")
    assert rc == 0
    assert json.loads((team / R.RESULTS_FILE).read_text())["complete"] is False


def test_release_runs_missing_and_combines_ledgers(team, tasks, tmp_path):
    w1, w2 = tmp_path / "w1", tmp_path / "w2"
    assert cli.main(["run", "--local", "--code", str(team), "--tasks", str(tasks / "ta"), "--work", str(w1)]) == 0
    assert cli.main(["run", "--local", "--code", str(team), "--tasks", str(tasks / "tb"), "--work", str(w2)]) == 0
    out = tmp_path / "c.zip"
    assert cli.main(["release", str(team), "--tasks", str(tasks), "--work", str(w1), "--work", str(w2),
                     "--only", "ta", "tb", "-o", str(out)]) == 0
    shutil.rmtree(team / "results")
    w3 = tmp_path / "w3"
    assert cli.main(["release", str(team), "--tasks", str(tasks), "--work", str(w3), "--only", "ta", "tb",
                     "--run-missing", "-o", str(out)]) == 0
    assert json.loads((team / R.RESULTS_FILE).read_text())["complete"]


def test_validate_results_dir(team):
    from tsarena import validate as V

    (team / "results").mkdir()
    (team / "results" / "notes.txt").write_text("x")
    assert any("results/notes.txt" in e for e in V.check_tree(team).errors)


def test_check_results_rejects():
    base = {"format": R.FORMAT, "code_hash": "abc", "cells": [
        {"task_id": "ta", "seed": 0, "status": "ok", "test_wql": 0.3, "test_mse": 0.1, "budget_s": 900.0,
         "task_fingerprint": "f"}]}
    assert R.check_results(base, "abc", ["ta"], [0], {"ta": 900.0}, {"ta": "f"}) == []
    assert R.check_results(base, "other")  # other code
    assert R.check_results(base, "abc", budgets={"ta": 600.0})  # longer budget than official
    assert R.check_results(base, "abc", task_ids=["tb"])  # unknown task
    assert R.check_results(base, "abc", seeds=[1])
    assert R.check_results(base, "abc", fingerprints={"ta": "g"})
    bad = json.loads(json.dumps(base))
    bad["cells"][0]["test_wql"] = float("nan")
    assert R.check_results(bad)
    bad["cells"] = base["cells"] * 2
    assert any("duplicate" in e for e in R.check_results(bad))
    assert R.check_results({"format": "x", "cells": []})
    assert R.check_results([])


def test_release_doc_commands_parse(monkeypatch):
    """Every tsarena command in docs/release.md and the template's AGENTS.md table parses with the real CLI."""
    import re
    import shlex

    calls = []
    for name in ("cmd_run", "cmd_release", "cmd_pack", "cmd_smoke", "cmd_sweep", "cmd_build"):
        monkeypatch.setattr(cli, name, lambda a, n=name: calls.append(n) or 0)
    texts = [(KIT / "docs" / "release.md").read_text(), (KIT / "template" / "AGENTS.md").read_text()]
    cmds = []
    for t in texts:
        for block in re.findall(r"```bash\n(.*?)```", t, flags=re.DOTALL):
            cmds += [ln for ln in block.splitlines() if ln.startswith("tsarena ")]
        cmds += [m for m in re.findall(r"`(tsarena [^`]+)`", t) if "<" not in m and "..." not in m]
    assert any(" release " in c for c in cmds)
    for c in cmds:
        argv = shlex.split(c)[1:]
        if argv[0] in ("release", "run", "pack", "smoke", "sweep", "build") and len(argv) > 1:
            assert cli.main(argv) == 0, c
    assert "cmd_release" in calls and "cmd_run" in calls
