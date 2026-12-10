"""Packaged resources and the `lookalike`, `new` and `pack` subcommands."""

import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

from tsarena import cli, packaged

KIT = Path(__file__).resolve().parents[1]
STARTERS = ["constant", "dlinear", "patchtst", "mtan"]


def test_resources_in_sync():
    r = subprocess.run([sys.executable, str(KIT / "scripts" / "sync_resources.py"), "--check"],
                       capture_output=True, text=True, check=False)
    assert r.returncode == 0, f"{r.stdout}\nrun: python scripts/sync_resources.py"


def test_resources_present():
    assert packaged.schema_names() == sorted(p.stem for p in (KIT / "schemas").glob("*.yaml"))
    assert packaged.starter_names() == sorted(STARTERS)
    t = packaged.root() / "template"
    for rel in ("team.yaml", "submission/model.py", "submission/design_card.yaml", "docs/architecture.md",
                ".gitignore"):
        assert (t / rel).is_file(), rel
    assert packaged.load_schema("hidden_a1")["id"] == "hidden_a1"


def _fill(team: Path):
    y = yaml.safe_load((team / "team.yaml").read_text())
    y["team"], y["members"] = "test-team", ["m-a1b2"]
    (team / "team.yaml").write_text(yaml.safe_dump(y))


@pytest.mark.parametrize("source", ["template", *STARTERS])
def test_new_then_validate(tmp_path, source, capsys):
    team = tmp_path / "team"
    assert cli.main(["new", str(team), "--from", source]) == 0
    assert yaml.safe_load((team / "team.yaml").read_text())["team"] == "unnamed-team"  # placeholder
    assert (team / "docs" / "architecture.md").is_file() == (source == "template")
    if source != "template":
        assert (team / "submission" / "model.py").read_bytes() == \
            (KIT / "starters" / source / "submission" / "model.py").read_bytes()
    _fill(team)
    assert cli.main(["validate", "--code", str(team)]) == 0, capsys.readouterr().out


def test_new_refuses_nonempty_and_unknown(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "f").write_text("")
    assert cli.main(["new", str(tmp_path / "x")]) == 2
    assert cli.main(["new", str(tmp_path / "y"), "--from", "nope"]) == 2


def test_pack_contents(tmp_path, capsys):
    team = tmp_path / "team"
    cli.main(["new", str(team)])
    _fill(team)
    (team / "submission" / "__pycache__").mkdir()
    (team / "submission" / "__pycache__" / "model.cpython-312.pyc").write_bytes(b"\0")
    (team / "submission" / ".pytest_cache").mkdir()
    (team / "submission" / ".pytest_cache" / "README.md").write_text("x")
    (team / "notes.txt").write_text("not uploaded")
    out = tmp_path / "submission.zip"
    capsys.readouterr()
    assert cli.main(["pack", str(team), "-o", str(out)]) == 0
    printed = capsys.readouterr().out
    names = zipfile.ZipFile(out).namelist()
    assert "team.yaml" in names and "submission/model.py" in names and "docs/architecture.md" in names
    assert all(n == "team.yaml" or n.split("/")[0] in ("submission", "docs") for n in names), names
    assert not any("__pycache__" in n or "/." in n for n in names), names
    assert hashlib.sha256(out.read_bytes()).hexdigest() in printed


def test_pack_refuses_on_validate_error(tmp_path, capsys):
    team = tmp_path / "team"
    cli.main(["new", str(team)])
    (team / "team.yaml").write_text("team: x\nmembers: []\n")  # pseudonym too short: an error
    out = tmp_path / "submission.zip"
    assert cli.main(["pack", str(team), "-o", str(out)]) != 0
    assert not out.exists()
    assert cli.main(["pack", str(team), "-o", str(team / "in.zip")]) != 0


def test_pack_refuses_zip_inside_repo(tmp_path):
    team = tmp_path / "team"
    cli.main(["new", str(team)])
    _fill(team)
    assert cli.main(["pack", str(team), "-o", str(team / "submission.zip")]) == 2


def test_lookalike_all_tiny(tmp_path):
    out = tmp_path / "lk"
    assert cli.main(["lookalike", "--all", "--out", str(out), "--max-windows", "16"]) == 0
    assert [d.name for d in cli.task_dirs(out)] == packaged.schema_names()
    assert cli.main(["lookalike", "--schema", "nope", "--out", str(out)]) == 2
