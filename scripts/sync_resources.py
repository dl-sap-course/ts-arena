"""Copy the canonical kit directories (schemas/, starters/, template/) into src/tsarena/resources/.

Run after editing any of them: `python scripts/sync_resources.py`. `--check` only reports drift
(exit 1), which is what tests/test_cli_resources.py does.
"""

from __future__ import annotations

import argparse
import filecmp
import shutil
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parents[1]
DEST = KIT / "src" / "tsarena" / "resources"
KINDS = ("schemas", "starters", "template")
SKIP = {"__pycache__", ".DS_Store", ".ipynb_checkpoints"}


def _files(root: Path) -> dict[str, Path]:
    out = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if p.is_file() and not (set(rel.parts) & SKIP) and p.suffix != ".pyc":
            out[rel.as_posix()] = p
    return out


def diff() -> list[str]:
    """Human-readable differences between the canonical sources and the packaged copies."""
    problems = []
    for kind in KINDS:
        src, dst = _files(KIT / kind), _files(DEST / kind) if (DEST / kind).is_dir() else {}
        for rel in sorted(src.keys() - dst.keys()):
            problems.append(f"missing in package: {kind}/{rel}")
        for rel in sorted(dst.keys() - src.keys()):
            problems.append(f"extra in package: {kind}/{rel}")
        for rel in sorted(src.keys() & dst.keys()):
            if not filecmp.cmp(src[rel], dst[rel], shallow=False):
                problems.append(f"differs: {kind}/{rel}")
    return problems


def sync() -> None:
    for kind in KINDS:
        if (DEST / kind).exists():
            shutil.rmtree(DEST / kind)
        shutil.copytree(KIT / kind, DEST / kind,
                        ignore=shutil.ignore_patterns(*SKIP, "*.pyc"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="report drift, do not copy")
    a = ap.parse_args(argv)
    if a.check:
        problems = diff()
        for p in problems:
            print(p)
        print("in sync" if not problems else "out of sync: run python scripts/sync_resources.py")
        return 1 if problems else 0
    sync()
    print(f"synced {', '.join(KINDS)} into {DEST.relative_to(KIT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
