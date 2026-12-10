"""Student onboarding: the template and the starters pass validate with zero warnings (once team.yaml is
filled in), the optional template workflow is well formed, the template README describes the zip upload, and every command in docs/quickstart.md parses."""

import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tsarena import cli
from tsarena import validate as V

KIT = Path(__file__).resolve().parents[1]
STARTERS = ["constant", "dlinear", "patchtst", "mtan"]


def _filled_copy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
    team = yaml.safe_load((dst / "team.yaml").read_text())
    team["team"], team["members"] = "test-team", ["m-a1b2"]
    (dst / "team.yaml").write_text(yaml.safe_dump(team))
    return dst


def _full_report(code: Path) -> V.Report:
    rep = V.validate_submission(code)
    assert rep.ok, rep.format()
    rep.extend(V.validate_runtime(code))
    return rep


def test_template_zero_warnings(tmp_path):
    rep = _full_report(_filled_copy(KIT / "template", tmp_path / "team"))
    assert rep.ok and rep.warnings == [], rep.format()


def test_template_placeholder_team_only_warns_members():
    rep = V.validate_submission(KIT / "template")
    assert rep.ok, rep.format()
    assert all("members" in w for w in rep.warnings), rep.format()


@pytest.mark.parametrize("name", STARTERS)
def test_starter_zero_warnings(tmp_path, name):
    rep = _full_report(_filled_copy(KIT / "starters" / name, tmp_path / name))
    assert rep.ok and rep.warnings == [], rep.format()


@pytest.mark.parametrize("name", STARTERS)
def test_starter_copied_into_template_zero_warnings(tmp_path, name):
    """Quickstart § 6: copy a starter's submission/ over the template's."""
    team = _filled_copy(KIT / "template", tmp_path / "team")
    shutil.rmtree(team / "submission")
    shutil.copytree(KIT / "starters" / name / "submission", team / "submission",
                    ignore=shutil.ignore_patterns("__pycache__"))
    rep = _full_report(team)
    assert rep.ok and rep.warnings == [], rep.format()


def test_template_files():
    t = KIT / "template"
    for f in ("README.md", "LICENSE", ".gitignore", "team.yaml", "ATTRIBUTION.md", "AGENTS.md", "CLAUDE.md",
              "submission/model.py", "submission/design_card.yaml"):
        assert (t / f).is_file(), f
    assert "MIT License" in (t / "LICENSE").read_text()
    # the template ships no CI workflow: teams keep their repository private on any host
    assert not (t / ".github").exists()

def _bash_blocks(md: str) -> list[str]:
    return re.findall(r"```bash\n(.*?)```", md, flags=re.DOTALL)


def _commands(block: str):
    """Yield the shell commands of a block, splitting on && and dropping comments and heredoc bodies."""
    lines, heredoc = [], None
    for line in block.splitlines():
        if heredoc:
            if line.strip() == heredoc:
                heredoc = None
            continue
        m = re.search(r"<<'?(\w+)'?", line)
        if m:
            heredoc = m.group(1)
        lines.append(line)
    for line in lines:
        cmd = []
        for tok in shlex.split(line, comments=True) + ["&&"]:
            if tok == "&&":
                if cmd:
                    yield cmd
                cmd = []
            else:
                cmd.append(tok)


def test_quickstart_commands_parse(monkeypatch):
    md = (KIT / "docs" / "quickstart.md").read_text()
    blocks = _bash_blocks(md)
    assert blocks
    for b in blocks:
        r = subprocess.run(["bash", "-n"], input=b, text=True, capture_output=True, check=False)
        assert r.returncode == 0, (b, r.stderr)

    calls = []
    for name in ("cmd_fetch", "cmd_build", "cmd_validate", "cmd_smoke", "cmd_run", "cmd_score",
                 "cmd_lookalike", "cmd_new", "cmd_pack", "cmd_release", "cmd_update"):
        monkeypatch.setattr(cli, name, lambda a, n=name: calls.append((n, a)) or 0)
    monkeypatch.setattr(V, "validate_submission", lambda *a, **k: V.Report())
    monkeypatch.setattr(V, "validate_runtime", lambda *a, **k: V.Report())

    seen = set()
    for b in blocks:
        for argv in _commands(b):
            if argv[0] == "tsarena" and argv[1:] != ["--help"]:
                assert cli.main(argv[1:]) == 0, argv
                seen.add(argv[1])
            elif argv[:3] == ["python", "-m", "tsarena.validate"]:
                with pytest.raises(SystemExit) as e:
                    raise SystemExit(V.main(argv[3:]))
                assert e.value.code == 0, argv
                seen.add("validate")
    assert {"fetch", "build", "validate", "smoke", "run", "score"} <= seen
    run = [a for n, a in calls if n == "cmd_run"]
    assert run and run[0].local and run[0].budget == 15


def test_quickstart_lookalike_snippet_runs(tmp_path):
    """Quickstart § 4 builds look-alikes from the kit's schemas; run its Python body on two schemas."""
    md = (KIT / "docs" / "quickstart.md").read_text()
    body = re.search(r"<<'PY'\n(.*?)\nPY", md, flags=re.DOTALL).group(1)
    schemas = tmp_path / "schemas"
    schemas.mkdir()
    for p in sorted((KIT / "schemas").glob("*.yaml"))[:2]:
        shutil.copy(p, schemas / p.name)
    r = subprocess.run([sys.executable, "-", str(schemas), str(tmp_path / "lookalike")], input=body, text=True,
                       capture_output=True, check=False, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode == 0, r.stderr
    assert len(cli.task_dirs(tmp_path / "lookalike")) == 2
