"""tsarena update: replaces the kit folder, keeps a backup, reports local edits, never touches team code."""

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from tsarena.update import UpdateError, changelog_since, local_changes, read_zip, update


def _kit(root: Path, version: str, files: dict) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    man = {rel: hashlib.sha256((root / rel).read_bytes()).hexdigest() for rel in files}
    (root / "KIT_MANIFEST.json").write_text(json.dumps({"version": version, "files": man}))
    return root


def _zip(tmp: Path, version: str, files: dict) -> Path:
    src = _kit(tmp / f"src-{version}" / f"ts-arena-{version}", version, files)
    z = tmp / f"ts-arena-{version}.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                zf.write(p, f"ts-arena-{version}/{p.relative_to(src)}")
    return z


CHANGELOG = "# Kit changelog\n\n## 0.2.0 (2027-03-10)\n\n- Action needed: rename x.\n\n## 0.1.0 (2026-11-19)\n\n- first\n"


def test_update_keeps_backup_reports_edits_and_spares_team(tmp_path):
    kit = _kit(tmp_path / "arena" / "kit", "0.1.0", {"README.md": "v1", "starters/a.py": "x = 1\n"})
    team = tmp_path / "arena" / "team"
    team.mkdir()
    (team / "model.py").write_text("mine\n")
    (kit / "starters/a.py").write_text("x = 2  # my tweak\n")  # a student edit inside the kit
    (kit / "notes.txt").write_text("my notes\n")
    z = _zip(tmp_path, "0.2.0", {"README.md": "v2", "starters/a.py": "x = 1\n", "CHANGELOG.md": CHANGELOG})
    logs = []
    r = update(z, kit=kit, yes=True, install=False, log=logs.append)
    assert r["updated"] and r["old"] == "0.1.0" and r["new"] == "0.2.0"
    assert r["changed"] == ["starters/a.py"] and r["added"] == ["notes.txt"]
    assert (kit / "README.md").read_text() == "v2" and not (kit / "notes.txt").exists()
    bak = Path(r["backup"])
    assert (bak / "starters/a.py").read_text().startswith("x = 2") and (bak / "notes.txt").exists()
    assert (team / "model.py").read_text() == "mine\n"  # team folder untouched
    text = "\n".join(logs)
    assert "changed  starters/a.py" in text and "Action needed: rename x." in text and "0.1.0 (2026" not in text


def test_update_refuses_downgrade_and_unsafe_zips(tmp_path):
    kit = _kit(tmp_path / "kit", "0.2.0", {"README.md": "v2"})
    old = _zip(tmp_path, "0.1.0", {"README.md": "v1"})
    with pytest.raises(UpdateError, match="already 0.2.0"):
        update(old, kit=kit, yes=True, install=False, log=lambda m: None)
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("ts-arena-9.0.0/KIT_MANIFEST.json", "{}")
        zf.writestr("ts-arena-9.0.0/../../evil.py", "x")
    with pytest.raises(UpdateError, match="unsafe path"):
        read_zip(bad)
    nomani = tmp_path / "nomani.zip"
    with zipfile.ZipFile(nomani, "w") as zf:
        zf.writestr("ts-arena-9.0.0/README.md", "x")
    with pytest.raises(UpdateError, match="KIT_MANIFEST"):
        read_zip(nomani)


def test_no_change_when_declined(tmp_path):
    kit = _kit(tmp_path / "kit", "0.1.0", {"README.md": "v1"})
    z = _zip(tmp_path, "0.2.0", {"README.md": "v2"})
    r = update(z, kit=kit, yes=False, install=False, log=lambda m: None, ask=lambda q: "n")
    assert r == {"updated": False} and (kit / "README.md").read_text() == "v1"
    assert local_changes(kit) == ("0.1.0", [], [])


def test_changelog_since():
    kit = Path(__file__).resolve().parents[1]
    assert "1.0.0" in changelog_since(kit, None) and changelog_since(kit, "99.0.0") == ""


def test_team_version_series_and_writer(tmp_path):
    """team.yaml's tsarena_version follows the kit: template and starters match, update rewrites it, validate warns."""
    import glob

    from tsarena import __version__
    from tsarena import update as U
    from tsarena import validate as V

    series = V.kit_series()
    assert series == U.team_series(__version__)
    kit = Path(__file__).resolve().parents[1]
    for p in [kit / "template" / "team.yaml", *map(Path, glob.glob(str(kit / "starters" / "*" / "team.yaml")))]:
        assert f'tsarena_version: "{series}"' in p.read_text(), p
    t = tmp_path / "team"
    t.mkdir()
    (t / "team.yaml").write_text('# my comment\nteam: "abc"\nmembers: ["m-a1b2"]\ntsarena_version: "0.1.*"\n')
    rep = V.check_team(t / "team.yaml")
    assert any("tsarena update --team" in w for w in rep.warnings)
    assert U.set_team_version(t, __version__) and not U.set_team_version(t, __version__)
    txt = (t / "team.yaml").read_text()
    assert txt.startswith("# my comment\n") and f'tsarena_version: "{series}"' in txt
    assert V.check_team(t / "team.yaml").warnings == []
    (t / "team.yaml").write_text('team: "abc"\nmembers: ["m-a1b2"]\ntsarena_version: "latest"\n')
    assert not V.check_team(t / "team.yaml").ok


def test_update_sets_team_version_when_up_to_date(tmp_path, monkeypatch, capsys):
    """`tsarena update --team` sets tsarena_version even when there is nothing to update."""
    from tsarena import __version__, cli
    from tsarena import update as U

    monkeypatch.setattr(U, "git_update", lambda **k: {"updated": False})
    kit = Path(__file__).resolve().parents[1]
    t = tmp_path / "team"
    t.mkdir()
    (t / "team.yaml").write_text('team: "abc"\nmembers: []\ntsarena_version: "0.1.*"\n')
    assert cli.main(["update", "--kit", str(kit), "--team", str(t), "--yes"]) == 0
    assert f'tsarena_version: "{U.team_series(__version__)}"' in (t / "team.yaml").read_text()
    assert "commit this change" in capsys.readouterr().out
