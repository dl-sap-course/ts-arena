"""tsarena update, git route: fast-forward to the newest release tag, refuse local edits, the daily notice."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tsarena import update as U

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def _g(cwd, *args):
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True)


def _release(pub: Path, version: str, extra: dict | None = None) -> None:
    (pub / "pyproject.toml").write_text(f'[project]\nname = "tsarena"\nversion = "{version}"\n')
    log = pub / "CHANGELOG.md"
    old = log.read_text() if log.exists() else "# Kit changelog\n"
    head, _, rest = old.partition("\n")
    log.write_text(f"{head}\n\n## {version} (2027-01-01)\n\n- release {version}\n{rest}")
    for rel, text in (extra or {}).items():
        (pub / rel).parent.mkdir(parents=True, exist_ok=True)
        (pub / rel).write_text(text)
    _g(pub, "add", "-A")
    _g(pub, "-c", "user.name=t", "-c", "user.email=t@example.org", "commit", "-q", "-m", f"ts-arena {version}")
    _g(pub, "tag", f"v{version}")
    _g(pub, "push", "-q", "origin", "HEAD:main", "--tags")


@pytest.fixture
def repos(tmp_path):
    origin = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True)
    pub = tmp_path / "pub"
    subprocess.run(["git", "clone", "-q", str(origin), str(pub)], check=True, capture_output=True)
    _release(pub, "0.1.0", {"starters/a.py": "x = 1\n"})
    kit = tmp_path / "kit"
    subprocess.run(["git", "clone", "-q", "--branch", "main", str(origin), str(kit)], check=True, capture_output=True)
    return pub, kit


def test_up_to_date(repos):
    _, kit = repos
    r = U.git_update(kit=kit, yes=True, install=False, log=lambda *a: None)
    assert r == {"updated": False, "old": "0.1.0", "new": "0.1.0"}


def test_fast_forward_to_newest_tag(repos):
    pub, kit = repos
    _release(pub, "0.2.0", {"starters/a.py": "x = 2\n"})
    _release(pub, "0.10.0", {"starters/b.py": "y = 1\n"})  # 0.10 > 0.2: numeric, not text order
    lines = []
    r = U.git_update(kit=kit, yes=True, install=False, log=lines.append)
    assert r["updated"] and r["old"] == "0.1.0" and r["new"] == "0.10.0"
    assert (kit / "starters" / "a.py").read_text() == "x = 2\n" and (kit / "starters" / "b.py").is_file()
    out = "\n".join(lines)
    assert "## 0.10.0" in out and "## 0.2.0" in out and "## 0.1.0" not in out


def test_local_edits_are_never_overwritten(repos):
    pub, kit = repos
    _release(pub, "0.2.0", {"starters/a.py": "x = 2\n"})
    (kit / "starters" / "a.py").write_text("my edit\n")
    with pytest.raises(U.UpdateError, match="starters/a.py"):
        U.git_update(kit=kit, yes=True, install=False, log=lambda *a: None)
    assert (kit / "starters" / "a.py").read_text() == "my edit\n"
    _g(kit, "stash", "-q")
    assert U.git_update(kit=kit, yes=True, install=False, log=lambda *a: None)["updated"]


def test_declined_and_zip_route_hint(repos, tmp_path):
    pub, kit = repos
    _release(pub, "0.2.0")
    r = U.git_update(kit=kit, install=False, log=lambda *a: None, ask=lambda q: "n")
    assert not r["updated"] and U.kit_version(kit) == "0.1.0"
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(U.UpdateError, match="not a git clone"):
        U.git_update(kit=plain, yes=True, install=False)


def test_notice_once_a_day_and_offline(repos, monkeypatch):
    pub, kit = repos
    monkeypatch.delenv("TSARENA_NO_UPDATE_CHECK")
    assert U.newer_version(kit) is None
    _release(pub, "0.2.0")
    assert U.newer_version(kit) is None  # cached for a day
    cache = json.loads(U._cache_path().read_text())
    assert U.newer_version(kit, now=cache["checked_at"] + U.CHECK_EVERY_S + 1) == "0.2.0"
    U._cache_path().unlink()
    _g(kit, "remote", "set-url", "origin", str(kit.parent / "missing.git"))
    assert U.newer_version(kit) is None  # offline or gone: silent
    monkeypatch.setenv("TSARENA_NO_UPDATE_CHECK", "1")
    U._cache_path().unlink()
    assert U.newer_version(kit) is None


def test_release_tags_order():
    assert [t for _, t in U.release_tags(["v0.2.0", "v0.10.0", "v0.9.1", "latest", "v1.0"])] == [
        "v0.2.0", "v0.9.1", "v0.10.0"]
