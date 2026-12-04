"""`tsarena update [ts-arena-<version>.zip]`: bring the kit folder to a new version, safely.

Two routes:
- git (kit cloned from the public kit repository; no zip argument): fetch the release tags, show what changed,
  fast-forward to the newest tag. Refused while you have edits to kit files (they would be overwritten); your
  team folder is never touched. Then steps 4-7 below.
- zip (kit unpacked from ts-arena-<version>.zip), the steps below.

Your team's code lives in its own folder (team/ in the quickstart layout) and is never touched. The kit folder
(kit/) is replaced; the old one is kept next to it as kit.<old version>.bak, so nothing you changed there is lost.

Steps:
1. read the zip: one top folder ts-arena-<version>/ with KIT_MANIFEST.json; unsafe paths are refused;
   a version that is not newer is refused unless --force;
2. compare the current kit with its own KIT_MANIFEST.json and list the files you changed or added there;
3. move kit/ to kit.<old version>.bak, unpack the new kit into kit/;
4. reinstall it (`pip install -e kit`) with this Python, unless --no-install;
5. built tasks (--tasks): list those whose test windows differ from the new kit's reference list (rebuild them);
6. team code (--team): run `python -m tsarena.validate` on it with the new kit;
7. print the CHANGELOG entries newer than your old version; entries marked "Action needed" need you.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

TAG_RE = re.compile(r"^v(\d+\.\d+\.\d+)$")
CHECK_EVERY_S = 24 * 3600

IGNORED_PARTS = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}


class UpdateError(Exception):
    pass


def version_tuple(v: str) -> tuple:
    return tuple(int(x) if x.isdigit() else x for x in re.split(r"[.\-+]", str(v)))


def installed_kit_dir() -> Path | None:
    """The kit folder this tsarena was installed from (editable install: <kit>/src/tsarena)."""
    p = Path(__file__).resolve().parents[2]
    return p if (p / "pyproject.toml").is_file() else None


def read_zip(zip_path) -> tuple[zipfile.ZipFile, str, dict]:
    """(zip, top folder, manifest) after checking paths and layout."""
    try:
        z = zipfile.ZipFile(zip_path)
    except (OSError, zipfile.BadZipFile) as e:
        raise UpdateError(f"not a readable zip: {e}") from e
    names = z.namelist()
    tops = {n.split("/", 1)[0] for n in names if n.strip("/")}
    if len(tops) != 1:
        raise UpdateError(f"expected one top folder ts-arena-<version>/, found {sorted(tops)[:5]}")
    top = tops.pop()
    for n in names:
        parts = Path(n).parts
        if n.startswith(("/", "\\")) or ".." in parts or ":" in n:
            raise UpdateError(f"unsafe path in the zip: {n}")
        info = z.getinfo(n)
        if (info.external_attr >> 16) & 0o170000 == 0o120000:
            raise UpdateError(f"symbolic link in the zip: {n}")
    try:
        manifest = json.loads(z.read(f"{top}/KIT_MANIFEST.json"))
    except KeyError as e:
        raise UpdateError("the zip has no KIT_MANIFEST.json: download the kit from the leaderboard") from e
    return z, top, manifest


def local_changes(kit: Path) -> tuple[str | None, list[str], list[str]]:
    """(version, changed files, added files) of a kit folder against its own manifest."""
    mf = kit / "KIT_MANIFEST.json"
    if not mf.is_file():
        return None, [], []
    m = json.loads(mf.read_text())
    files = m.get("files", {})
    changed = [rel for rel, h in files.items()
               if not (kit / rel).is_file() or hashlib.sha256((kit / rel).read_bytes()).hexdigest() != h]
    added = []
    for p in sorted(kit.rglob("*")):
        if not p.is_file() or IGNORED_PARTS & set(p.parts) or any(x.endswith(".egg-info") for x in p.parts):
            continue
        rel = str(p.relative_to(kit))
        if rel not in files and rel != "KIT_MANIFEST.json":
            added.append(rel)
    return m.get("version"), sorted(changed), added


def stale_tasks(tasks_root: Path, kit: Path) -> list[str]:
    """Built tasks whose test windows differ from the new kit's reference hashes (rebuild them)."""
    ref = kit / "tests" / "data" / "window_hashes.json"
    if not ref.is_file() or not tasks_root.is_dir():
        return []
    want = {t: v.get("window_hash") for t, v in json.loads(ref.read_text()).get("tasks", {}).items()}
    out = []
    for d in sorted(p for p in tasks_root.iterdir() if (p / "handle.json").is_file()):
        h = json.loads((d / "handle.json").read_text()).get("window_hash")
        if d.name in want and want[d.name] != h:
            out.append(d.name)
    return out


def changelog_since(kit: Path, old: str | None) -> str:
    p = kit / "CHANGELOG.md"
    if not p.is_file():
        return ""
    keep, out = False, []
    for ln in p.read_text().splitlines():
        m = re.match(r"^## (\S+)", ln)
        if m:
            keep = old is None or version_tuple(m.group(1)) > version_tuple(old)
        if keep:
            out.append(ln)
    return "\n".join(out).strip()


def update(zip_path, kit: Path | None = None, team: Path | None = None, tasks: Path | None = None,
           yes: bool = False, force: bool = False, install: bool = True, log=print, ask=input) -> dict:
    kit = Path(kit) if kit else installed_kit_dir()
    if kit is None:
        raise UpdateError("cannot tell where your kit folder is: pass --kit DIR")
    z, top, manifest = read_zip(zip_path)
    new = str(manifest.get("version"))
    old, changed, added = local_changes(kit) if kit.exists() else (None, [], [])
    if old is not None and not force and version_tuple(new) <= version_tuple(old):
        raise UpdateError(f"the zip is version {new}; your kit is already {old} (use --force to reinstall)")
    backup = kit.with_name(f"{kit.name}.{old or 'old'}.bak")
    n = 1
    while backup.exists():
        n += 1
        backup = kit.with_name(f"{kit.name}.{old or 'old'}.bak{n}")
    log(f"Kit folder: {kit}  ({old or 'unknown version'} -> {new})")
    if changed or added:
        log("You changed files inside the kit folder (they stay in the backup; move what you need to your team folder):")
        for rel in changed:
            log(f"  changed  {rel}")
        for rel in added:
            log(f"  added    {rel}")
    if kit.exists():
        log(f"The current kit is kept as {backup}. Your team folder is not touched.")
    if not yes and ask("Update now? [y/N] ").strip().lower() not in ("y", "yes"):
        log("Nothing changed.")
        return {"updated": False}
    tmp = kit.with_name(f".{kit.name}.new")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for info in z.infolist():
        rel = info.filename[len(top) + 1:]
        if not rel or info.is_dir():
            continue
        dst = tmp / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        with z.open(info) as src, open(dst, "wb") as out:
            shutil.copyfileobj(src, out)
    if kit.exists():
        kit.rename(backup)
    tmp.rename(kit)
    result = {"updated": True, "old": old, "new": new, "backup": str(backup) if backup.exists() else None,
              "changed": changed, "added": added}
    return _finish(kit, old, result, team, tasks, install, log)


def team_series(version: str) -> str:
    major, minor = str(version).split(".")[:2]
    return f"{major}.{minor}.*"


def set_team_version(team: Path, version: str) -> bool:
    """Set tsarena_version in <team>/team.yaml to the kit's major.minor series, keeping the comments.
    Returns True when the file changed."""
    p = team / "team.yaml"
    if not p.is_file():
        return False
    s = p.read_text()
    line = f'tsarena_version: "{team_series(version)}"'
    new, n = re.subn(r"(?m)^tsarena_version:.*$", line, s)
    if n == 0:
        new = s.rstrip("\n") + "\n" + line + "\n"
    if new == s:
        return False
    p.write_text(new)
    return True


def _finish(kit: Path, old: str | None, result: dict, team, tasks, install: bool, log) -> dict:
    """Steps 4-7, shared by both routes: reinstall, stale tasks, validate the team code, changelog."""
    if install:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(kit)], check=False,
                           capture_output=True, text=True)  # pip's build chatter only matters on failure
        result["installed"] = r.returncode == 0
        log("Reinstalled the kit." if r.returncode == 0 else
            f"pip install failed:\n{(r.stdout + r.stderr)[-2000:]}\nRun:  {sys.executable} -m pip install -e {kit}")
    else:
        log(f"Now run:  pip install -e {kit}")
    if tasks:
        stale = stale_tasks(Path(tasks), kit)
        result["stale_tasks"] = stale
        if stale:
            log("These built tasks changed in this version; rebuild them:")
            log(f"  tsarena build {' '.join(stale)} --out {tasks}")
        else:
            log("Your built tasks are up to date.")
    if team:
        new = kit_version(kit)
        if new and set_team_version(Path(team), new):
            log(f"team.yaml: tsarena_version set to {team_series(new)} (commit this change).")
        r = subprocess.run([sys.executable, "-m", "tsarena.validate", str(team)], capture_output=True, text=True,
                           check=False)
        result["team_ok"] = r.returncode == 0
        log("Your team code passes `tsarena validate` with the new kit." if r.returncode == 0 else
            "Your team code needs changes for the new kit:\n" + (r.stdout + r.stderr)[-3000:])
    notes = changelog_since(kit, old)
    if notes:
        log("\nWhat changed (entries marked 'Action needed' need you):\n" + notes)
    return result


# ------------------------------------------------------------------------------------------------ git route


def _git(kit: Path, *args, timeout: float = 120, check: bool = True) -> str:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}  # never hang on a password prompt
    try:
        r = subprocess.run(["git", "-C", str(kit), *args], capture_output=True, text=True, timeout=timeout,
                           check=False, env=env)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise UpdateError(f"git {args[0]} failed: {e}") from e
    if check and r.returncode != 0:
        raise UpdateError(f"git {' '.join(args)} failed: {(r.stderr or r.stdout).strip()[-500:]}")
    return r.stdout


def is_git_kit(kit: Path | None) -> bool:
    return kit is not None and (kit / ".git").exists()


def kit_version(kit: Path) -> str | None:
    import tomllib

    try:
        return str(tomllib.loads((kit / "pyproject.toml").read_text())["project"]["version"])
    except (OSError, KeyError, ValueError):
        return None


def release_tags(names) -> list[tuple[tuple, str]]:
    """[(version tuple, tag)] for tags named vX.Y.Z, newest last."""
    out = []
    for n in names:
        m = TAG_RE.match(n.strip())
        if m:
            out.append((version_tuple(m.group(1)), n.strip()))
    return sorted(out)


def git_update(kit: Path | None = None, team: Path | None = None, tasks: Path | None = None, yes: bool = False,
               force: bool = False, install: bool = True, log=print, ask=input, remote: str = "origin") -> dict:
    kit = Path(kit) if kit else installed_kit_dir()
    if not is_git_kit(kit):
        raise UpdateError("this kit folder is not a git clone: pass the zip from the Student kit page "
                          "(tsarena update ts-arena-<version>.zip)")
    old = kit_version(kit)
    log(f"Kit folder: {kit} (version {old or 'unknown'}); fetching release tags from {remote} ...")
    _git(kit, "fetch", "--tags", "--quiet", remote)
    tags = release_tags(_git(kit, "tag", "--list", "v*").splitlines())
    if not tags:
        raise UpdateError(f"no release tags (vX.Y.Z) on {remote}")
    new_t, tag = tags[-1]
    new = tag[1:]
    _write_check_cache(new)
    if old is not None and not force and new_t <= version_tuple(old):
        log(f"Your kit is up to date ({old}).")
        return {"updated": False, "old": old, "new": new}
    dirty = [ln[3:] for ln in _git(kit, "status", "--porcelain", "--untracked-files=no").splitlines() if ln.strip()]
    if dirty:
        raise UpdateError("you changed files inside the kit folder: " + ", ".join(dirty[:10])
                          + ("" if len(dirty) <= 10 else f" and {len(dirty) - 10} more")
                          + ". Copy what you need to your team folder, then `git -C " + str(kit)
                          + " stash` (keeps your edits in git) and run `tsarena update` again.")
    stat = _git(kit, "diff", "--stat", "HEAD", tag, check=False).strip().splitlines()
    log(f"{old or 'unknown'} -> {new}: {stat[-1].strip() if stat else 'no file changes'} "
        f"(details: git -C {kit} diff HEAD {tag})")
    if not yes and ask("Update now? [y/N] ").strip().lower() not in ("y", "yes"):
        log("Nothing changed.")
        return {"updated": False, "old": old, "new": new}
    r = subprocess.run(["git", "-C", str(kit), "merge", "--ff-only", "--quiet", tag], capture_output=True,
                       text=True, check=False)
    if r.returncode != 0:  # local commits in the kit clone: never rewrite them
        raise UpdateError(f"cannot fast-forward to {tag} (did you commit inside the kit folder?). "
                          f"git says: {(r.stderr or r.stdout).strip()[-300:]}")
    log(f"Kit updated to {new}. Your team folder is not touched.")
    return _finish(kit, old, {"updated": True, "old": old, "new": new, "route": "git"}, team, tasks, install, log)


# ------------------------------------------------------------------------------------------------ new-version notice


def _cache_path() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "tsarena" / "update_check.json"


def _write_check_cache(latest: str) -> None:
    try:
        p = _cache_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"checked_at": time.time(), "latest": latest}))
    except OSError:
        pass


def newer_version(kit: Path | None = None, remote: str = "origin", now: float | None = None) -> str | None:
    """The newest release tag if it is newer than this kit, else None. Git clones only, at most one network
    check a day (cached), 4 s timeout, silent on any failure. TSARENA_NO_UPDATE_CHECK=1 turns it off."""
    if os.environ.get("TSARENA_NO_UPDATE_CHECK"):
        return None
    kit = Path(kit) if kit else installed_kit_dir()
    if not is_git_kit(kit):
        return None
    cur = kit_version(kit)
    if cur is None:
        return None
    now = time.time() if now is None else now
    latest = None
    try:
        c = json.loads(_cache_path().read_text())
        if now - float(c["checked_at"]) < CHECK_EVERY_S:
            latest = c.get("latest")
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if latest is None:
        try:
            out = _git(kit, "ls-remote", "--tags", "--refs", remote, timeout=4)
        except UpdateError:
            _write_check_cache(cur)  # offline: do not retry on every command today
            return None
        tags = release_tags(ln.split("refs/tags/", 1)[-1] for ln in out.splitlines() if "refs/tags/" in ln)
        latest = tags[-1][1][1:] if tags else cur
        _write_check_cache(latest)
    return latest if version_tuple(latest) > version_tuple(cur) else None


def notice(log=None) -> None:
    """One line on stderr when a newer kit exists; never raises."""
    try:
        v = newer_version()
    except Exception:  # noqa: BLE001 - a notice must never break a command
        return
    if v:
        print(f"note: kit {v} is available (you have {kit_version(installed_kit_dir())}); "
              "run `tsarena update` and read the changes it prints", file=sys.stderr)

