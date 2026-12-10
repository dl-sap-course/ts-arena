"""Immutable run records.

A record lives at `<root>/<exp>/runs/<run_id>/`:

    manifest.json   written once at start (command, bundle git state, image id, config, versions)
    diff.patch      written once, only when the bundle was dirty and a diff was given
    cells.jsonl     one line per scored (task, seed) cell, appended, flushed and fsynced
    status.json     written once at exit: complete | failed | interrupted

run_id = <UTC start YYYYMMDDTHHMMSSZ>-<commit7>[-dirty]-<4 random hex>.

Nothing under `runs/` is edited or deleted. Bad runs are marked by appending to
`<root>/<exp>/runs/invalidations.yaml` (`invalidate`); a run whose process died without a status is
closed with `close_open`. `snapshot` / `check_growth` verify that only cells.jsonl and
invalidations.yaml grew and that nothing else changed.

Design: the root directory is an argument (no repository path), the git state of the
submission bundle is passed in (the runner VM has no repository), the container image id is part of the
manifest, and the disk guard reads ARENA_MIN_FREE_GB.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import signal
import sys
import time
import traceback
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import numpy as np
import yaml

KEY_FIELDS = ("exp", "task", "split", "submission", "seed", "config")
VERSIONS = ("numpy", "torch", "scipy", "pandas", "tsarena")
RUN_ID_RE = re.compile(r"^\d{8}T\d{6}Z-[0-9a-z]{7}(-dirty)?-[0-9a-f]{4}$")
APPEND_ONLY = ("cells.jsonl", "invalidations.yaml")
NO_COMMIT = "nocommit"


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_jsonable)


def cell_key(cell: dict) -> str:
    return hashlib.sha256(canonical({k: cell.get(k) for k in KEY_FIELDS}).encode()).hexdigest()[:16]


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def new_run_id(commit: str | None, dirty: bool, started: datetime | None = None) -> str:
    t = (started or datetime.now(UTC)).astimezone(UTC)
    c = (commit or NO_COMMIT)[:7].lower()
    return f"{t:%Y%m%dT%H%M%SZ}-{c}{'-dirty' if dirty else ''}-{secrets.token_hex(2)}"


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for p in VERSIONS:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return out


def _write_once(path: Path, obj) -> None:
    with open(path, "x") as f:  # "x": never overwrite
        if isinstance(obj, str):
            f.write(obj)
        else:
            json.dump(obj, f, indent=1, default=_jsonable)
            f.write("\n")


# ---------------------------------------------------------------- disk guard


def free_disk_gb(path) -> float:
    return shutil.disk_usage(path).free / 1e9


def wait_for_disk(path, min_gb: float | None = None, poll: float = 60.0) -> None:
    """Block while the disk holding `path` has less than `min_gb` free (default: env
    ARENA_MIN_FREE_GB, else 40). 0 disables the check."""
    if min_gb is None:
        min_gb = float(os.environ.get("ARENA_MIN_FREE_GB", "40"))
    p = Path(path)
    while not p.exists():
        p = p.parent
    warned = False
    while min_gb > 0 and (free := free_disk_gb(p)) < min_gb:
        if not warned:
            print(f"disk guard: {free:.1f} GB free < {min_gb:.0f} GB; waiting (free space, or set "
                  "ARENA_MIN_FREE_GB)", file=sys.stderr, flush=True)
            warned = True
        time.sleep(poll)


# ---------------------------------------------------------------- writing a run


class Run:
    """One run record. Use as a context manager: status.json is written on exit (complete, failed
    or interrupted; SIGTERM counts as interrupted).

    git: state of the submission bundle, {"commit": str, "dirty": bool, "diff": str (optional),
    "tag": str (optional)}; None for runs without a bundle (staff imports, tests)."""

    def __init__(self, root, exp: str, kind: str = "eval", *, script: str = "", config: dict | None = None,
                 git: dict | None = None, image_id: str | None = None, code_hash: str | None = None,
                 argv=None, source: dict | None = None, started: datetime | None = None, note: str = ""):
        self.root = Path(root)
        wait_for_disk(self.root)  # a new run waits while the disk is nearly full
        self.exp = exp
        g = dict(git or {})
        self.commit, self.dirty = g.get("commit"), bool(g.get("dirty", False))
        self.id = new_run_id(self.commit, self.dirty, started)
        self.path = self.root / exp / "runs" / self.id
        self.path.mkdir(parents=True, exist_ok=False)
        self.code_hash = code_hash
        self.image_id = image_id
        started = (started or datetime.now(UTC)).astimezone(UTC)
        diff = g.get("diff") or ""
        manifest = {
            "run_id": self.id,
            "experiment": exp,
            "kind": kind,
            "script": script,
            "argv": list(sys.argv if argv is None else argv),
            "config": config or {},
            "commit": self.commit,
            "dirty": self.dirty,
            "tag": g.get("tag"),
            "diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None,
            "code_hash": code_hash,
            "image_id": image_id,
            "versions": _versions(),
            "host": platform.node(),
            "pid": os.getpid(),
            "started": started.isoformat(timespec="microseconds"),
            "source": source,
            "note": note,
        }
        _write_once(self.path / "manifest.json", manifest)
        if diff:
            _write_once(self.path / "diff.patch", diff)
        self._f = open(self.path / "cells.jsonl", "a")  # noqa: SIM115 - closed in close()
        self.n_new = self.n_reused = 0
        self.extra: dict = {}
        self.closed = False

    def add(self, cell: dict) -> dict:
        c = {"exp": self.exp, "seed": None, "config": {}, **cell}
        c["cell_key"] = cell_key(c)
        c["code_hash"] = self.code_hash
        c["image_id"] = self.image_id
        self._f.write(canonical(c) + "\n")
        self._f.flush()
        os.fsync(self._f.fileno())
        self.n_new += 1
        return c

    def reuse(self, prev: dict) -> None:
        self._f.write(canonical({"reused": prev["cell_key"], "from_run": prev["run_id"]}) + "\n")
        self._f.flush()
        self.n_reused += 1

    def close(self, status: str, error: str | None = None) -> None:
        self._f.close()
        self.closed = True
        _write_once(self.path / "status.json", {
            "status": status,
            "finished": datetime.now(UTC).isoformat(timespec="seconds"),
            "cells_new": self.n_new,
            "cells_reused": self.n_reused,
            "error": error,
            **self.extra,
        })

    def __enter__(self):
        def _term(signum, frame):
            signal.signal(signal.SIGTERM, signal.SIG_IGN)  # only the first SIGTERM interrupts
            raise KeyboardInterrupt(f"signal {signum}")

        try:
            self._old_term = signal.signal(signal.SIGTERM, _term)
        except ValueError:  # not in the main thread
            self._old_term = None
        return self

    def __exit__(self, et, ev, tb):
        if self._old_term is not None:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)  # never die while writing the status
        try:
            if et is None or (et is SystemExit and not ev.code):
                self.close("complete")
            elif et is KeyboardInterrupt or et is BrokenPipeError:
                self.close("interrupted", f"{et.__name__}: {ev}")
            else:
                self.close("failed", "".join(traceback.format_exception(et, ev, tb))[-4000:])
        finally:
            if self._old_term is not None:
                signal.signal(signal.SIGTERM, self._old_term)
        return False


# ---------------------------------------------------------------- reading, invalidating, closing


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            if i != len(lines) - 1:  # only a killed run's last line may be truncated
                raise


def _match(cell: dict, filt: dict | None) -> bool:
    for k, pat in (filt or {}).items():
        v = cell.get(k)
        pats = pat if isinstance(pat, list) else [pat]
        if not any(fnmatch.fnmatchcase(str(v), str(p)) for p in pats):
            return False
    return True


def iter_runs(root, exps=None):
    """(manifest with status, run dir) for every record under root."""
    for d in sorted(Path(root).glob("*/runs")):
        if exps and d.parent.name not in exps:
            continue
        for rd in sorted(p for p in d.iterdir() if p.is_dir()):
            man = json.loads((rd / "manifest.json").read_text())
            st = rd / "status.json"
            man["status"] = json.loads(st.read_text())["status"] if st.exists() else "open"
            yield man, rd


def invalidations(root, exp: str) -> list[dict]:
    p = Path(root) / exp / "runs" / "invalidations.yaml"
    return (yaml.safe_load(p.read_text()) or []) if p.exists() else []


def cells(root, exps=None, valid_only: bool = False) -> list[dict]:
    """All cells with run metadata (`run_status` = the run's status; a cell's own `status` is kept) and invalidations applied (`invalid` = reason or None)."""
    out = []
    invs: dict[str, list[dict]] = {}
    for man, rd in iter_runs(root, exps):
        exp = man["experiment"]
        if exp not in invs:
            invs[exp] = invalidations(root, exp)
        for c in read_jsonl(rd / "cells.jsonl"):
            if "reused" in c:
                continue
            c.update(run_id=man["run_id"], started=man["started"], run_status=man["status"],
                     dirty=man.get("dirty"), kind=man["kind"], invalid=None)
            for inv in invs[exp]:
                if inv["run_id"] == c["run_id"] and _match(c, inv.get("cells")):
                    c["invalid"] = f"{inv.get('status', 'invalid')}: {inv.get('reason', '')}"
            out.append(c)
    return [c for c in out if not c["invalid"]] if valid_only else out


def invalidate(root, exp: str, run_id: str, reason: str, *, cells: dict | None = None,
               superseded_by: str | None = None, status: str = "invalid") -> dict:
    """Append an invalidation entry (whole run, or the cells matching `cells`)."""
    d = Path(root) / exp / "runs"
    if not (d / run_id).is_dir():
        raise ValueError(f"unknown run {run_id}")
    if superseded_by and not (d / superseded_by).is_dir():
        raise ValueError(f"unknown run {superseded_by}")
    entry = {"run_id": run_id, "status": status, "reason": reason,
             "date": datetime.now(UTC).date().isoformat()}
    if cells:
        entry["cells"] = cells
    if superseded_by:
        entry["superseded_by"] = superseded_by
    with open(d / "invalidations.yaml", "a") as f:  # append only
        f.write(yaml.safe_dump([entry], sort_keys=False, allow_unicode=True))
    return entry


def close_open(run_dir, reason: str) -> None:
    """Write the missing status.json of a run whose process died without one (write-once)."""
    rd = Path(run_dir)
    if (rd / "status.json").exists():
        raise ValueError(f"{rd.name} already has a status")
    man = json.loads((rd / "manifest.json").read_text())
    pid = man.get("pid")
    if pid and man.get("host") == platform.node() and pid != os.getpid():
        try:
            os.kill(pid, 0)
            raise ValueError(f"{rd.name}: process {pid} is still alive; stop it first")
        except ProcessLookupError:
            pass
        except PermissionError:
            raise ValueError(f"{rd.name}: process {pid} exists; stop it first") from None
    n = sum(1 for c in read_jsonl(rd / "cells.jsonl") if "reused" not in c)
    _write_once(rd / "status.json", {"status": "interrupted", "closed_by_hand": True,
                                     "finished": datetime.now(UTC).isoformat(timespec="seconds"),
                                     "cells_new": n, "cells_reused": 0, "error": reason})


# ---------------------------------------------------------------- immutability check


def snapshot(root) -> dict:
    """{relative path: (size, sha256)} of every file under the records root."""
    root = Path(root)
    return {str(p.relative_to(root)): (p.stat().st_size, file_sha256(p))
            for p in sorted(root.rglob("*")) if p.is_file()}


def _prefix_ok(root: Path, rel: str, old_size: int, old_sha: str) -> bool:
    with open(root / rel, "rb") as f:
        return hashlib.sha256(f.read(old_size)).hexdigest() == old_sha


def check_growth(root, before: dict) -> list[str]:
    """Problems since `before` (a snapshot): deleted files, changed files, or append-only files that
    did not only grow. New files are allowed."""
    root = Path(root)
    now = snapshot(root)
    errs = []
    for rel, (size, sha) in before.items():
        if rel not in now:
            errs.append(f"deleted: {rel}")
            continue
        if now[rel][1] == sha:
            continue
        if Path(rel).name in APPEND_ONLY and now[rel][0] >= size and _prefix_ok(root, rel, size, sha):
            continue
        errs.append(f"modified: {rel}")
    return errs
