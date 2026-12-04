"""Packaged kit resources: hidden-task schemas, starters and the team-repository template.

The canonical sources are the kit's top-level ``schemas/``, ``starters/`` and ``template/``
directories; ``scripts/sync_resources.py`` copies them into ``src/tsarena/resources/`` so that a pip
or git-URL install ships them (package data). Read them through this module, never by path.
"""

from __future__ import annotations

import shutil
from importlib import resources as _ir
from pathlib import Path

KINDS = ("schemas", "starters", "template")
# Never packaged or copied out: caches, editor and OS litter.
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", ".ipynb_checkpoints")


def root():
    """The packaged resources directory (a Traversable; a real directory for normal installs)."""
    return _ir.files("tsarena") / "resources"


def schema_names() -> list[str]:
    return sorted(p.name[:-5] for p in (root() / "schemas").iterdir() if p.name.endswith(".yaml"))


def starter_names() -> list[str]:
    return sorted(p.name for p in (root() / "starters").iterdir() if p.is_dir() and p.name != "__pycache__")


def load_schema(name: str) -> dict:
    import yaml

    p = root() / "schemas" / f"{name}.yaml"
    if not p.is_file():
        raise KeyError(f"unknown schema {name!r}; packaged: {', '.join(schema_names())}")
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def copy_tree(src, dst: Path) -> None:
    """Copy a packaged directory (Traversable) to `dst`, skipping IGNORE patterns."""
    with _ir.as_file(src) as real:
        shutil.copytree(real, dst, ignore=IGNORE, dirs_exist_ok=True)
