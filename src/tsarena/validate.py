"""Public static checks for a submission (`tsarena validate`).

These checks give fast, readable feedback. They are not the security boundary: the VM sandbox
(no network, read-only mounts, fixed image, no test targets in any container) is. The VM also runs
a private, stricter rule set whose findings lead to human review, never to an automatic reject.

Rules implemented here (RULES.md § 7 explains them to students):
- layout: submission/model.py, submission/design_card.yaml, team.yaml;
- size: whole tree <= 2 MB, each .py <= 200 KB, allow-listed text extensions only, no binary content;
- imports: allow list mirroring the image, plus an explicit deny list (pretrained-model packages,
  network, processes, serialization, file system, `time`);
- dynamic code: exec/eval/compile/__import__/open/globals/..., getattr on a module with a computed name,
  dunder escapes (`__globals__`, `__subclasses__`, ...);
- file access: np.load/torch.load/read_csv/... anywhere in submission/;
- hard-coded data: numeric literal sequences > 64 numbers, > 2,000 numeric constants per module,
  string literals > 4 KB (errors); long high-entropy or base64-like strings (warnings);
- `config`, `build_model` and `synthetic_batches` may use TaskSpec fields only through arithmetic and
  thresholds: no exact-value tests (except `n_channels == 1`), no lookup tables keyed by a field,
  no dataset names. `config` must also be pure (whitelisted calls, constant globals only);
  `augment` gets the same dataset-name checks (file, network and `time` rules apply module-wide);
- hook signatures.

Runtime checks (`check_config_purity`, `count_params`, `check_param_cap`) need the submission imported.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .api import TaskSpec

MAX_TREE_BYTES = 2 * 1024 * 1024
MAX_PY_BYTES = 200 * 1024
# Optional architecture page (shown on the board after staff review). Never mounted into the sandbox.
DOCS_DIR = "docs"
DOCS_PAGE = "docs/architecture.md"
DOCS_ASSET_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".json", ".csv"}
MAX_DOCS_PAGE_BYTES = 100 * 1024
MAX_DOCS_ASSET_BYTES = 1024 * 1024
MAX_DOCS_TOTAL_BYTES = 3 * 1024 * 1024
RESULTS_DIR = "results"  # tsarena.results: self-reported results, own caps, not code
RESULTS_FILES = {"results/results.json", "results/RESULTS.md"}
MAX_RESULTS_BYTES = 512 * 1024
MAX_STRING_BYTES = 4 * 1024
MAX_LITERAL_SEQ = 64
MAX_NUMERIC_CONSTANTS = 2000
PARAM_CAP = 25_000_000
MAX_CONFIG_JSON_BYTES = 16 * 1024

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".venv", ".ipynb_checkpoints"}
TEXT_EXTENSIONS = {".py", ".yaml", ".yml", ".md", ".txt", ".toml"}
TEXT_NAMES = {"LICENSE", "LICENCE", "NOTICE", "AUTHORS", ".gitignore", ".gitattributes", ".editorconfig"}
BINARY_EXTENSIONS = {".pt", ".pth", ".ckpt", ".bin", ".safetensors", ".npy", ".npz", ".pkl", ".pickle", ".h5",
                     ".hdf5", ".onnx", ".zip", ".gz", ".tgz", ".tar", ".bz2", ".xz", ".7z", ".parquet", ".feather",
                     ".arrow", ".csv", ".tsv", ".json", ".jsonl", ".mat", ".joblib", ".so", ".dll", ".dylib",
                     ".pyc", ".pyd", ".whl", ".egg", ".png", ".jpg", ".jpeg", ".gif", ".pdf", ".ipynb"}
MAGIC = {b"PK\x03\x04": "zip", b"\x93NUMPY": "numpy", b"\x89HDF": "hdf5", b"\x1f\x8b": "gzip", b"BZh": "bzip2",
         b"\xfd7zXZ": "xz", b"PAR1": "parquet", b"\x7fELF": "ELF", b"\x80\x02": "pickle", b"\x80\x03": "pickle",
         b"\x80\x04": "pickle", b"\x80\x05": "pickle", b"ARROW1": "arrow"}
LFS_POINTER = b"version https://git-lfs.github.com/spec/"

# Import roots a submission may use (they are in the image). Anything else is rejected.
ALLOWED_IMPORT_ROOTS = {
    "torch", "numpy", "scipy", "einops", "torchdiffeq", "sklearn", "pandas", "math", "cmath", "random",
    "typing", "typing_extensions", "dataclasses", "functools", "itertools", "collections", "abc", "enum",
    "numbers", "operator", "copy", "warnings", "statistics", "__future__", "tsarena", "submission",
}
# Denied even though the root is allowed (or listed for a clearer error message).
DENIED_MODULES = {
    "transformers", "chronos", "huggingface_hub", "datasets", "timm", "safetensors", "accelerate", "peft",
    "torchvision.models", "torch.hub", "torch.utils.model_zoo", "torch.utils.cpp_extension", "torch.package",
    "torch.multiprocessing", "torch.distributed", "torch.utils.data.datapipes",
    "requests", "urllib", "urllib3", "http", "httpx", "aiohttp", "socket", "ssl", "ftplib", "smtplib", "telnetlib",
    "subprocess", "multiprocessing", "threading", "concurrent", "asyncio", "signal", "ctypes", "cffi",
    "pickle", "cPickle", "dill", "cloudpickle", "joblib", "shelve", "marshal", "copyreg",
    "zipfile", "tarfile", "gzip", "bz2", "lzma", "zlib", "base64", "binascii", "codecs",
    "os", "sys", "pathlib", "shutil", "glob", "io", "tempfile", "importlib", "pkgutil", "inspect", "gc",
    "builtins", "time", "datetime", "sqlite3", "mmap", "resource", "platform", "atexit",
    "tsarena.store", "tsarena.loop", "tsarena.run", "tsarena.cli", "tsarena.submission", "tsarena.validate",
    "tsarena.records", "tsarena.tasks", "tsarena.lookalike", "tsarena.score",
}
BANNED_CALLS = {"exec", "eval", "compile", "__import__", "open", "globals", "locals", "vars", "breakpoint",
                "input", "exit", "quit", "memoryview"}
BANNED_DUNDERS = {"__globals__", "__builtins__", "__subclasses__", "__code__", "__closure__", "__bases__",
                  "__mro__", "__loader__", "__spec__", "__import__", "__getattribute__", "__reduce__",
                  "__reduce_ex__", "__setstate__", "__file__", "__path__"}
# Attribute calls that read or write files (np.load, torch.save, df.to_csv, Path.read_text, ...).
FILE_ATTRS = {"fromfile", "tofile", "loadtxt", "savetxt", "genfromtxt", "memmap", "from_file", "load_library",
              "read_text", "read_bytes", "write_text", "write_bytes", "listdir", "scandir", "walk", "iterdir",
              "savez", "savez_compressed", "to_csv", "to_pickle", "to_parquet", "load_state_dict_from_url",
              "download_url_to_file", "system", "popen"}
FILE_ATTRS_ON_LIB = {"load", "save"}  # flagged only on torch / numpy / pandas / scipy.io
_READ_ATTR = re.compile(r"^read_[a-z_]+$")  # pandas.read_csv and friends

# TaskSpec fields. Exact-value tests are allowed on these only:
TASK_FIELDS = {f.name for f in dataclasses.fields(TaskSpec)}
EQUALITY_EXEMPT = {"regime", "views", "quantile_levels"}
EQUALITY_ALLOWED_VALUES = {"n_channels": {1}}
CONFIG_BUILTINS = {"min", "max", "abs", "int", "float", "round", "len", "range", "bool", "str", "dict", "list",
                   "tuple", "sorted", "sum", "any", "all", "isinstance", "enumerate", "zip", "pow", "divmod",
                   "reversed", "set", "frozenset", "ValueError", "TypeError", "RuntimeError", "AssertionError",
                   "NotImplementedError", "KeyError"}
DATASET_NAMES = re.compile(
    # Public benchmark names. The evaluator runs further checks of its own.
    r"(?<![a-z0-9])(ett[hm]?[12]?|weather|physionet|physio|ushcn|human[ _-]?activity|activity|"
    r"m4|m5|gift[ _-]?eval|monash)(?![a-z0-9])", re.IGNORECASE)

REQUIRED_FILES = ("submission/model.py", "submission/design_card.yaml", "team.yaml")
HOOK_ARITY = {"build_model": 2, "config": 1, "loss": 3, "configure_optimizers": 2, "synthetic_batches": 3,
              "augment": 3, "train_step": 5}
TEAM_NAME = re.compile(r"^[A-Za-z0-9 _-]{3,32}$")
MEMBER_ID = re.compile(r"^[A-Za-z]{1,4}-?[A-Za-z0-9]{2,8}$")


@dataclass
class Report:
    ok: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def error(self, msg: str) -> None:
        self.errors.append(msg)
        self.ok = False

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def extend(self, other: Report) -> None:
        for e in other.errors:
            self.error(e)
        self.warnings.extend(other.warnings)

    def format(self) -> str:
        lines = [f"ERROR   {e}" for e in self.errors] + [f"WARNING {w}" for w in self.warnings]
        lines.append("validate: OK" if self.ok else f"validate: FAILED ({len(self.errors)} errors)")
        return "\n".join(lines)


# ------------------------------------------------------------------------------------------ tree checks

def _git_visible(root: Path) -> set[str] | None:
    """Files git would submit (tracked + untracked, minus .gitignore), or None outside a git work tree.
    The VM receives `git archive` of the tagged commit, so ignored local data (tasks/, look-alikes) is not checked."""
    import subprocess  # staff-side kit code, not student code

    try:
        r = subprocess.run(["git", "-C", str(root), "ls-files", "-co", "--exclude-standard", "-z"],
                           capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    return {x for x in r.stdout.decode("utf-8", "replace").split("\0") if x}


def _iter_files(root: Path):
    visible = _git_visible(root)
    for p in sorted(root.rglob("*")):
        if visible is not None and p.relative_to(root).as_posix() not in visible:
            continue
        if any(part in SKIP_DIRS for part in p.relative_to(root).parts):
            continue
        if p.is_symlink():
            yield p, "symlink"
        elif p.is_file():
            yield p, "file"


def sniff_binary(data: bytes) -> str | None:
    """Return a reason if `data` is not plain UTF-8 text, else None."""
    if data.startswith(LFS_POINTER):
        return "Git LFS pointer"
    for magic, kind in MAGIC.items():
        if data.startswith(magic):
            return f"{kind} file content"
    if b"\x00" in data:
        return "contains NUL bytes"
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return "not UTF-8 text"
    return None


def check_tree(code_dir: Path) -> Report:
    rep = Report()
    total = 0
    docs_total = 0
    basenames: dict[str, str] = {}
    for p, kind in _iter_files(code_dir):
        rel = p.relative_to(code_dir).as_posix()
        if kind == "symlink":
            rep.error(f"{rel}: symbolic links are not allowed")
            continue
        size = p.stat().st_size
        if rel.split("/", 1)[0] == RESULTS_DIR:  # self-reported results: written by `tsarena release` only
            if rel not in RESULTS_FILES:
                rep.error(f"{rel}: only {' and '.join(sorted(RESULTS_FILES))} belong in {RESULTS_DIR}/ "
                          f"(made by `tsarena release`)")
            elif size > MAX_RESULTS_BYTES:
                rep.error(f"{rel}: {size} bytes, over the {MAX_RESULTS_BYTES // 1024} KB limit")
            elif sniff_binary(p.read_bytes()):
                rep.error(f"{rel}: not plain UTF-8 text")
            continue
        if rel.split("/", 1)[0] == DOCS_DIR:  # architecture page and its figures: own rules and caps
            docs_total += size
            ext = p.suffix.lower()
            if rel.endswith(".md"):
                if rel != DOCS_PAGE:
                    rep.error(f"{rel}: the only Markdown file allowed in docs/ is {DOCS_PAGE}")
                elif size > MAX_DOCS_PAGE_BYTES:
                    rep.error(f"{rel}: {size} bytes, over the {MAX_DOCS_PAGE_BYTES // 1024} KB limit")
                elif sniff_binary(p.read_bytes()):
                    rep.error(f"{rel}: not plain UTF-8 text")
                elif re.search(r"<\s*(script|iframe|object|embed|style)\b", p.read_text("utf-8", "replace"), re.I):
                    rep.warn(f"{rel}: raw HTML is shown as text on the board, not rendered")
            elif ext in DOCS_ASSET_EXTENSIONS:
                if size > MAX_DOCS_ASSET_BYTES:
                    rep.error(f"{rel}: {size} bytes, over the 1 MB limit per figure or data file")
                if p.name in basenames:
                    rep.error(f"{rel}: same file name as {basenames[p.name]} (figures are referenced by name)")
                basenames[p.name] = rel
            else:
                rep.error(f"{rel}: not allowed in docs/ (allowed: architecture.md and "
                          f"{' '.join(sorted(DOCS_ASSET_EXTENSIONS))}; no SVG or HTML)")
            continue
        total += size
        ext = p.suffix.lower()
        if ext in BINARY_EXTENSIONS:
            rep.error(f"{rel}: '{ext}' files are not allowed (no data, weights or binaries; use YAML for settings)")
            continue
        if ext not in TEXT_EXTENSIONS and p.name not in TEXT_NAMES:
            rep.error(f"{rel}: extension not allowed (allowed: {' '.join(sorted(TEXT_EXTENSIONS))})")
            continue
        reason = sniff_binary(p.read_bytes())
        if reason:
            rep.error(f"{rel}: binary content ({reason})")
        if ext == ".py" and size > MAX_PY_BYTES:
            rep.error(f"{rel}: {size} bytes, over the {MAX_PY_BYTES // 1024} KB limit per Python file")
    if total > MAX_TREE_BYTES:
        rep.error(f"repository is {total / 1e6:.2f} MB, over the 2 MB cap (docs/ not counted)")
    if docs_total > MAX_DOCS_TOTAL_BYTES:
        rep.error(f"docs/ is {docs_total / 1e6:.2f} MB, over the 3 MB cap")
    return rep


def check_layout(code_dir: Path) -> Report:
    rep = Report()
    for f in REQUIRED_FILES:
        if not (code_dir / f).is_file():
            rep.error(f"missing required file {f}")
    return rep


# ------------------------------------------------------------------------------------------ team.yaml

def kit_series(version: str | None = None) -> str:
    """'1.0.*' for kit 1.0.x: the value of team.yaml's tsarena_version."""
    if version is None:
        from . import __version__ as version
    major, minor = str(version).split(".")[:2]
    return f"{major}.{minor}.*"


def check_team(path: Path) -> Report:
    import yaml

    rep = Report()
    try:
        team = yaml.safe_load(path.read_text()) or {}
    except Exception as e:  # noqa: BLE001
        rep.error(f"team.yaml: not valid YAML ({e})")
        return rep
    if not isinstance(team, dict):
        rep.error("team.yaml: must be a mapping with keys 'team' and 'members'")
        return rep
    tv = team.get("tsarena_version")
    if tv is not None:
        if not isinstance(tv, str) or not re.fullmatch(r"\d+\.\d+\.\*", tv):
            rep.error(f"team.yaml: tsarena_version must look like \"{kit_series()}\" (got {tv!r})")
        elif tv != kit_series():
            rep.warn(f"team.yaml: tsarena_version is {tv} but this kit is {kit_series()}: run `tsarena update --team "
                     f"<this folder>` (it sets the line), and check the CHANGELOG entries marked 'Action needed'")
    unknown = set(team) - {"team", "members", "tsarena_version"}
    if unknown:
        rep.error(f"team.yaml: unknown keys {sorted(unknown)} (only team, members and tsarena_version; no names or e-mails)")
    name = team.get("team")
    if not isinstance(name, str) or not TEAM_NAME.match(name):
        rep.error("team.yaml: 'team' must be a pseudonym of 3-32 characters (letters, digits, space, _ or -)")
    members = team.get("members") or []
    if not isinstance(members, list):
        rep.error("team.yaml: 'members' must be a list of member ids issued by the course team")
        return rep
    if not members:
        rep.warn("team.yaml: 'members' is empty; add the member ids issued by the course team before the first counted submission")
    if len(members) > 3:
        rep.error("team.yaml: a team has 1 to 3 members")
    for m in members:
        s = str(m)
        if "@" in s or re.fullmatch(r"\d{5,}", s) or not MEMBER_ID.match(s):
            rep.error(f"team.yaml: member '{s}' is not a member id issued by the course team (no e-mails, names or matriculation numbers)")
    return rep


# ------------------------------------------------------------------------------------------ Python checks

def _dotted(node: ast.AST) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _module_denied(name: str) -> str | None:
    parts = name.split(".")
    for i in range(len(parts), 0, -1):
        if ".".join(parts[:i]) in DENIED_MODULES:
            return ".".join(parts[:i])
    return None


def _shannon(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


_B64 = re.compile(r"[A-Za-z0-9+/=_-]{128,}")
_HEX = re.compile(r"(?:0x)?[0-9a-fA-F]{128,}")


def _is_number(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float, complex)) and not isinstance(node.value, bool)


def _count_numbers(node: ast.AST) -> int:
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return sum(_count_numbers(e) for e in node.elts)
    return 1 if _is_number(node) else 0


def _docstring_nodes(tree: ast.AST) -> set[int]:
    ids = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body:
            first = n.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                ids.add(id(first.value))
    return ids


class _ModuleChecker(ast.NodeVisitor):
    """Module-wide rules: imports, dynamic code, file access, hard-coded data, dataset names."""

    def __init__(self, rel: str, tree: ast.Module, rep: Report, local_modules: set[str]):
        self.rel, self.rep, self.local = rel, rep, local_modules
        self.aliases: dict[str, str] = {}  # local name -> imported module path
        self.docstrings = _docstring_nodes(tree)
        self.n_numbers = 0
        self.seen_seq: set[int] = set()

    def loc(self, node) -> str:
        return f"{self.rel}:{getattr(node, 'lineno', '?')}"

    # imports
    def _check_import(self, name: str, node, level: int = 0) -> None:
        if level > 0:
            return  # relative import inside submission/
        root = name.split(".")[0]
        denied = _module_denied(name)
        if denied:
            self.rep.error(f"{self.loc(node)}: import of '{name}' is not allowed ('{denied}' is banned)")
        elif root not in ALLOWED_IMPORT_ROOTS and root not in self.local:
            self.rep.error(f"{self.loc(node)}: import of '{name}' is not allowed (not in the image allow list)")

    def visit_Import(self, node: ast.Import) -> None:
        for a in node.names:
            self._check_import(a.name, node)
            self.aliases[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        self._check_import(mod, node, node.level)
        for a in node.names:
            if a.name == "*":
                self.rep.error(f"{self.loc(node)}: 'from {mod} import *' is not allowed")
                continue
            full = f"{mod}.{a.name}" if mod else a.name
            if node.level == 0:
                denied = _module_denied(full)
                if denied and not _module_denied(mod):
                    self.rep.error(f"{self.loc(node)}: import of '{full}' is not allowed ('{denied}' is banned)")
            self.aliases[a.asname or a.name] = full

    # calls and attributes
    def _resolve(self, node) -> str | None:
        d = _dotted(node)
        if d is None:
            return None
        head, _, rest = d.partition(".")
        base = self.aliases.get(head, head)
        return f"{base}.{rest}" if rest else base

    def visit_Call(self, node: ast.Call) -> None:
        f = node.func
        if isinstance(f, ast.Name):
            if f.id in BANNED_CALLS and f.id not in self.aliases:
                what = "file access" if f.id == "open" else "dynamic code"
                self.rep.error(f"{self.loc(node)}: call to '{f.id}()' is not allowed ({what})")
            if f.id in {"getattr", "setattr", "delattr", "hasattr"} and node.args:
                target = node.args[0]
                is_module = isinstance(target, (ast.Name, ast.Attribute)) and (
                    (_dotted(target) or "").split(".")[0] in self.aliases)
                literal = len(node.args) > 1 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)
                if is_module and not literal:
                    self.rep.error(f"{self.loc(node)}: {f.id}() on a module with a computed name is not allowed")
                if f.id != "getattr" and is_module:
                    self.rep.error(f"{self.loc(node)}: {f.id}() on a module is not allowed")
        resolved = self._resolve(f) if isinstance(f, ast.Attribute) else None
        if resolved:
            denied = _module_denied(resolved.rsplit(".", 1)[0]) if "." in resolved else None
            if denied:
                self.rep.error(f"{self.loc(node)}: use of '{resolved}' is not allowed ('{denied}' is banned)")
            attr = resolved.rsplit(".", 1)[-1]
            base = resolved.split(".")[0]
            if attr in FILE_ATTRS or _READ_ATTR.match(attr) or (
                    attr in FILE_ATTRS_ON_LIB and base in {"torch", "numpy", "pandas", "scipy"}):
                self.rep.error(f"{self.loc(node)}: '{resolved}()' reads or writes files; submissions do no file I/O")
            if resolved in {"importlib.import_module", "builtins.__import__"}:
                self.rep.error(f"{self.loc(node)}: dynamic import is not allowed")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in BANNED_DUNDERS:
            self.rep.error(f"{self.loc(node)}: access to '{node.attr}' is not allowed")
        elif node.attr == "__dict__":
            self.rep.warn(f"{self.loc(node)}: '__dict__' access will be reviewed")
        elif node.attr == "modules" and isinstance(node.value, ast.Name) and node.value.id == "sys":
            self.rep.error(f"{self.loc(node)}: sys.modules access is not allowed")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == "__builtins__":
            self.rep.error(f"{self.loc(node)}: access to '__builtins__' is not allowed")

    def visit_Global(self, node: ast.Global) -> None:
        self.rep.warn(f"{self.loc(node)}: 'global' statement will be reviewed (no state may persist between calls)")

    # hard-coded data
    def _seq(self, node) -> None:
        if id(node) in self.seen_seq:
            return
        for sub in ast.walk(node):
            self.seen_seq.add(id(sub))
        n = _count_numbers(node)
        if n > MAX_LITERAL_SEQ:
            self.rep.error(f"{self.loc(node)}: literal with {n} numbers (limit {MAX_LITERAL_SEQ}); "
                           "hard-coded data is not allowed")
        elif n > 16:
            self.rep.warn(f"{self.loc(node)}: literal with {n} numbers will be reviewed")

    def visit_List(self, node):
        self._seq(node)
        self.generic_visit(node)

    visit_Tuple = visit_List
    visit_Set = visit_List

    def visit_Dict(self, node: ast.Dict) -> None:
        n = sum(_count_numbers(v) for v in node.values if v is not None) + sum(
            _count_numbers(k) for k in node.keys if k is not None)
        if n > MAX_LITERAL_SEQ:
            self.rep.error(f"{self.loc(node)}: dict literal with {n} numbers (limit {MAX_LITERAL_SEQ})")
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        v = node.value
        if _is_number(node):
            self.n_numbers += 1
            return
        if isinstance(v, bytes):
            if len(v) > MAX_STRING_BYTES:
                self.rep.error(f"{self.loc(node)}: bytes literal of {len(v)} bytes (limit 4 KB)")
            elif len(v) > 64:
                self.rep.warn(f"{self.loc(node)}: bytes literal of {len(v)} bytes will be reviewed")
            return
        if not isinstance(v, str):
            return
        nbytes = len(v.encode())
        if nbytes > MAX_STRING_BYTES:
            self.rep.error(f"{self.loc(node)}: string literal of {nbytes} bytes (limit 4 KB)")
            return
        compact = re.sub(r"\s+", "", v)
        is_doc = id(node) in self.docstrings
        if not is_doc and len(v) > 256 and _shannon(v) > 4.5:
            self.rep.warn(f"{self.loc(node)}: long high-entropy string (will be reviewed)")
        elif _B64.search(compact) or _HEX.search(compact):
            self.rep.warn(f"{self.loc(node)}: base64- or hex-like string (will be reviewed)")
        if not is_doc and DATASET_NAMES.search(v):
            self.rep.warn(f"{self.loc(node)}: string mentions a dataset name ({DATASET_NAMES.search(v).group(0)!r}); "
                          "code may not depend on dataset identity")

    def finish(self) -> None:
        if self.n_numbers > MAX_NUMERIC_CONSTANTS:
            self.rep.error(f"{self.rel}: {self.n_numbers} numeric constants (limit {MAX_NUMERIC_CONSTANTS})")


# ------------------------------------------------------------------------------------------ TaskSpec use

def _module_constants(tree: ast.Module) -> tuple[set[str], set[str], dict[str, ast.FunctionDef]]:
    """(immutable constant names, mutable global names, module-level functions)."""
    const, mutable, funcs = set(), set(), {}

    def immutable(v) -> bool:
        if isinstance(v, ast.Constant):
            return True
        if isinstance(v, ast.UnaryOp):
            return immutable(v.operand)
        if isinstance(v, ast.Tuple):
            return all(immutable(e) for e in v.elts)
        if isinstance(v, ast.BinOp):
            return immutable(v.left) and immutable(v.right)
        return False

    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs[n.name] = n
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            for t in targets:
                for name in [x.id for x in ast.walk(t) if isinstance(x, ast.Name)]:
                    (const if n.value is not None and immutable(n.value) else mutable).add(name)
    return const - mutable, mutable, funcs


class _SpecUseChecker(ast.NodeVisitor):
    """Checks one function that receives a TaskSpec.

    strict=True (config and helpers it calls): pure, whitelisted calls, constant globals only.
    strict=False (build_model, synthetic_batches): only the fingerprint rules.
    """

    def __init__(self, rel, fn: ast.FunctionDef, spec_params: set[str], rep: Report, strict: bool,
                 consts: set[str], mutables: set[str], funcs: dict, aliases: dict[str, str], visited: set[str]):
        self.rel, self.fn, self.rep, self.strict = rel, fn, rep, strict
        self.spec = set(spec_params)
        self.consts, self.mutables, self.funcs, self.aliases, self.visited = consts, mutables, funcs, aliases, visited
        self.alias_field: dict[str, str] = {}  # local name -> TaskSpec field it copies
        self.derived: set[str] = set()  # local names computed from fields
        self.locals = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
        self.docstrings = _docstring_nodes(fn)

    def loc(self, node) -> str:
        return f"{self.rel}:{getattr(node, 'lineno', '?')} in {self.fn.name}()"

    def field_of(self, node) -> str | None:
        """TaskSpec field read directly (task.n_channels) or through a plain alias (C = task.n_channels)."""
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in self.spec:
            return node.attr
        if isinstance(node, ast.Name):
            return self.alias_field.get(node.id)
        return None

    def tainted(self, node) -> bool:
        for sub in ast.walk(node):
            f = self.field_of(sub)
            if f and f not in EQUALITY_EXEMPT:
                return True
            if isinstance(sub, ast.Name) and sub.id in self.derived:
                return True
        return False

    def run(self) -> None:
        for stmt in self.fn.body:
            self.visit(stmt)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        for t in node.targets:
            for name in [x.id for x in ast.walk(t) if isinstance(x, ast.Name)]:
                self.locals.add(name)
                f = self.field_of(node.value)
                if f and isinstance(t, ast.Name):
                    self.alias_field[name] = f
                elif self.tainted(node.value):
                    self.derived.add(name)
            if not isinstance(t, ast.Name):
                self.visit(t)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self.visit(node.value)
        if isinstance(node.target, ast.Name):
            self.locals.add(node.target.id)
            if self.tainted(node.value):
                self.derived.add(node.target.id)

    def visit_For(self, node: ast.For) -> None:
        for name in [x.id for x in ast.walk(node.target) if isinstance(x, ast.Name)]:
            self.locals.add(name)
        self.generic_visit(node)

    def visit_comprehension(self, node: ast.comprehension) -> None:
        for name in [x.id for x in ast.walk(node.target) if isinstance(x, ast.Name)]:
            self.locals.add(name)
        self.generic_visit(node)

    def visit_ListComp(self, node):
        for g in node.generators:
            self.visit(g)
        for k in ("elt", "key", "value"):
            if hasattr(node, k):
                self.visit(getattr(node, k))

    visit_SetComp = visit_ListComp
    visit_GeneratorExp = visit_ListComp
    visit_DictComp = visit_ListComp

    def visit_FunctionDef(self, node) -> None:
        if self.strict:
            self.rep.error(f"{self.loc(node)}: nested function definitions are not allowed in config()")
        self.locals.add(node.name)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node) -> None:
        if self.strict:
            self.rep.error(f"{self.loc(node)}: lambdas are not allowed in config()")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if isinstance(node.value, ast.Name) and node.value.id in self.spec:
            if node.attr not in TASK_FIELDS:
                self.rep.error(f"{self.loc(node)}: 'task.{node.attr}' is not a TaskSpec field")
            return
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if not self.strict or not isinstance(node.ctx, ast.Load):
            return
        n = node.id
        if n in self.locals or n in self.spec or n in self.consts or n in CONFIG_BUILTINS or n in {"True", "False", "None"}:
            return
        if n in self.funcs:
            return
        if n in self.mutables:
            self.rep.error(f"{self.loc(node)}: config() reads the mutable global '{n}'; use a constant or a local")
        elif self.aliases.get(n) == "math" or n == "math":
            return
        else:
            self.rep.error(f"{self.loc(node)}: config() may not use '{n}' (only TaskSpec fields, literals, "
                           "locals, constants, math and simple builtins)")

    def visit_Global(self, node) -> None:
        self.rep.error(f"{self.loc(node)}: 'global' is not allowed in {self.fn.name}()")

    visit_Nonlocal = visit_Global

    def visit_Call(self, node: ast.Call) -> None:
        f = node.func
        if self.strict:
            if isinstance(f, ast.Name):
                if f.id in self.funcs and f.id not in self.visited:
                    self.visited.add(f.id)
                    helper = self.funcs[f.id]
                    params = {a.arg for a in helper.args.args + helper.args.kwonlyargs}
                    _SpecUseChecker(self.rel, helper, params, self.rep, True, self.consts, self.mutables, self.funcs,
                                    self.aliases, self.visited).run()
                elif f.id not in self.funcs and f.id not in CONFIG_BUILTINS:
                    self.rep.error(f"{self.loc(node)}: config() may not call '{f.id}()'")
            elif isinstance(f, ast.Attribute):
                d = _dotted(f) or ""
                head = d.split(".")[0]
                is_math = self.aliases.get(head, head) == "math"
                is_method = isinstance(f.value, (ast.Name, ast.Constant, ast.Dict, ast.List)) and not is_math and (
                    head in self.locals or isinstance(f.value, (ast.Constant, ast.Dict, ast.List)))
                if not (is_math or (is_method and f.attr in {"get", "items", "keys", "values", "update", "copy",
                                                             "append", "extend", "setdefault", "format", "lower",
                                                             "upper", "startswith", "endswith", "split", "join"})):
                    self.rep.error(f"{self.loc(node)}: config() may not call '{d or f.attr}()'")
        # lookup keyed by a field: {7: ...}.get(task.n_channels)
        if isinstance(f, ast.Attribute) and f.attr in {"get", "index", "count", "__getitem__"}:
            for a in node.args[:1]:
                if self.tainted(a):
                    self.rep.error(f"{self.loc(node)}: lookup keyed by a TaskSpec field (exact-value test); "
                                   "use thresholds or arithmetic")
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        sl = node.slice
        elts = sl.elts if isinstance(sl, ast.Tuple) else [sl]
        keyed = [e for e in elts if not isinstance(e, ast.Slice) and self.tainted(e)]
        if keyed and not self.tainted(node.value):
            table = isinstance(node.value, (ast.Dict, ast.List, ast.Tuple)) or (
                isinstance(node.value, ast.Name) and (node.value.id in self.consts or node.value.id in self.mutables))
            if table or self.strict:
                self.rep.error(f"{self.loc(node)}: lookup table indexed by a TaskSpec field is an exact-value test; "
                               "use thresholds or arithmetic")
            elif any(self.field_of(e) for e in keyed):
                self.rep.warn(f"{self.loc(node)}: indexing by a TaskSpec field will be reviewed")
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        operands = [node.left] + node.comparators
        for i, op in enumerate(node.ops):
            if not isinstance(op, (ast.Eq, ast.NotEq, ast.In, ast.NotIn, ast.Is, ast.IsNot)):
                continue
            a, b = operands[i], operands[i + 1]
            for x, other in ((a, b), (b, a)):
                f = self.field_of(x)
                if f in EQUALITY_EXEMPT:
                    continue
                if f is not None:
                    allowed = EQUALITY_ALLOWED_VALUES.get(f, set())
                    if isinstance(op, (ast.Eq, ast.NotEq)) and isinstance(other, ast.Constant) and other.value in allowed:
                        continue
                    self.rep.error(f"{self.loc(node)}: exact-value test on TaskSpec field '{f}' "
                                   "(only thresholds and arithmetic; 'n_channels == 1' is the one exception)")
                    break
                if self.tainted(x) and not (isinstance(other, ast.Constant) and other.value == 0):
                    self.rep.warn(f"{self.loc(node)}: equality test on a value derived from TaskSpec "
                                  "fields will be reviewed")
                    break
        self.generic_visit(node)

    def visit_Match(self, node: ast.Match) -> None:
        if self.tainted(node.subject) or self.field_of(node.subject) not in (None, *EQUALITY_EXEMPT):
            self.rep.error(f"{self.loc(node)}: 'match' on a TaskSpec field is an exact-value test")
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str) and id(node) not in self.docstrings:
            m = DATASET_NAMES.search(node.value)
            if m:
                self.rep.error(f"{self.loc(node)}: dataset name {m.group(0)!r} in {self.fn.name}(); "
                               "configuration may not depend on dataset identity")


def _spec_params(fn: ast.FunctionDef) -> set[str]:
    """Names of the TaskSpec parameter(s) by the contract's positions."""
    pos = {"config": 0, "build_model": 1, "synthetic_batches": 1}.get(fn.name)  # augment: no TaskSpec argument
    args = fn.args.args
    names = {args[pos].arg} if pos is not None and len(args) > pos else set()
    for a in args:  # annotated TaskSpec parameters anywhere
        if a.annotation is not None and "TaskSpec" in ast.unparse(a.annotation):
            names.add(a.arg)
    return names


def _check_identifier_names(rel: str, fn: ast.FunctionDef, rep: Report) -> None:
    for n in ast.walk(fn):
        name = n.id if isinstance(n, ast.Name) else n.arg if isinstance(n, ast.arg) else None
        if name and DATASET_NAMES.search(name.replace("_", " ")):
            rep.warn(f"{rel}:{n.lineno} in {fn.name}(): identifier '{name}' looks like a dataset name")


def check_python(rel: str, source: str, rep: Report, local_modules: set[str], is_model: bool = False) -> None:
    try:
        tree = ast.parse(source, filename=rel)
    except SyntaxError as e:
        rep.error(f"{rel}:{e.lineno}: syntax error: {e.msg}")
        return
    mc = _ModuleChecker(rel, tree, rep, local_modules)
    mc.visit(tree)
    mc.finish()
    consts, mutables, funcs = _module_constants(tree)
    for name in ("config", "build_model", "synthetic_batches", "augment"):
        fn = funcs.get(name)
        if fn is None:
            continue
        strict = name == "config"
        _SpecUseChecker(rel, fn, _spec_params(fn), rep, strict, consts, mutables, funcs, mc.aliases, {name}).run()
        _check_identifier_names(rel, fn, rep)
    if is_model:
        for hook in ("build_model", "config"):
            if hook not in funcs:
                rep.error(f"{rel}: required function '{hook}' is missing")
        for hook, arity in HOOK_ARITY.items():
            fn = funcs.get(hook)
            if fn is not None and len(fn.args.args) != arity and fn.args.vararg is None:
                rep.error(f"{rel}:{fn.lineno}: {hook}() must take {arity} positional arguments, "
                          f"got {len(fn.args.args)}")
        for n in tree.body:
            if isinstance(n, ast.ClassDef):
                _check_forward_state(rel, n, rep)


def _check_forward_state(rel: str, cls: ast.ClassDef, rep: Report) -> None:
    """Warn on `self.x = ...` inside forward(): state carried between predict calls is forbidden."""
    for fn in cls.body:
        if isinstance(fn, ast.FunctionDef) and fn.name == "forward":
            for n in ast.walk(fn):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, (ast.AugAssign, ast.AnnAssign)) else []
                for t in targets:
                    if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                        rep.warn(f"{rel}:{n.lineno}: {cls.name}.forward() assigns self.{t.attr}; "
                                 "no state may be carried between calls (checked at predict)")


# ------------------------------------------------------------------------------------------ entry point

def validate_submission(code_dir, card: bool = True) -> Report:
    """Static checks on a student repository (the directory holding submission/ and team.yaml)."""
    code_dir = Path(code_dir)
    rep = Report()
    if not code_dir.is_dir():
        rep.error(f"{code_dir}: not a directory")
        return rep
    rep.extend(check_layout(code_dir))
    rep.extend(check_tree(code_dir))
    sub = code_dir / "submission"
    local = {p.stem for p in sub.glob("*.py")} | {p.name for p in sub.iterdir() if p.is_dir()} if sub.is_dir() else set()
    if sub.is_dir():
        for p in sorted(sub.rglob("*.py")):
            if any(part in SKIP_DIRS for part in p.parts):
                continue
            rel = p.relative_to(code_dir).as_posix()
            try:
                src = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue  # reported by check_tree
            check_python(rel, src, rep, local, is_model=(rel == "submission/model.py"))
    if (code_dir / "team.yaml").is_file():
        rep.extend(check_team(code_dir / "team.yaml"))
    card_path = sub / "design_card.yaml"
    if card and card_path.is_file():
        from .design_card import load_card, validate_card

        try:
            errs = validate_card(load_card(card_path))
        except Exception as e:  # noqa: BLE001
            errs = [f"cannot read design card: {e}"]
        for e in errs:
            rep.error(f"submission/design_card.yaml: {e}")
    return rep


# ------------------------------------------------------------------------------------------ runtime checks

def perturbed_specs(spec: TaskSpec) -> list[TaskSpec]:
    """Variants of `spec` that config() must handle without raising (hidden tasks differ from public ones)."""
    out = []
    for name in ("n_channels", "max_obs_per_window", "max_queries_per_window"):
        v = getattr(spec, name)
        for nv in {v + 1, max(1, v - 1), 2 * v, max(1, v // 2)}:
            if nv != v:
                out.append(dataclasses.replace(spec, **{name: nv}))
    for name in ("context_length", "horizon"):
        v = getattr(spec, name)
        for nv in (v * 2, max(1.0, v / 2) if spec.regime == "regular" else v / 2):
            out.append(dataclasses.replace(spec, **{name: float(round(nv)) if spec.regime == "regular" else nv}))
    if spec.regime == "regular":
        out.append(dataclasses.replace(spec, regime="irregular", views=("obs",)))
    elif float(spec.context_length).is_integer() and float(spec.horizon).is_integer():
        out.append(dataclasses.replace(spec, regime="regular", views=("grid", "obs")))
    return out


def default_specs() -> list[TaskSpec]:
    """Representative specs for local checks when no task is materialized."""
    reg = [TaskSpec("regular", c, 96.0, 96.0, views=("grid", "obs"), max_obs_per_window=1 << (96 * c - 1).bit_length(),
                    max_queries_per_window=96 * c) for c in (1, 3, 8, 21, 64, 128)]
    irr = [TaskSpec("irregular", c, 1.0, 0.5, views=("obs",), max_obs_per_window=m, max_queries_per_window=q)
           for c, m, q in ((1, 64, 16), (5, 256, 64), (12, 512, 128), (40, 1024, 256), (96, 2048, 512))]
    return reg + irr


def _call_config(module, spec: TaskSpec):
    cfg = module.config(spec)
    if not isinstance(cfg, dict):
        raise TypeError(f"config() returned {type(cfg).__name__}, expected dict")
    return cfg


def check_config_purity(module, specs: list[TaskSpec] | None = None, perturb: bool = True) -> list[str]:
    """Runtime check of config(): deterministic, JSON-able, small, 'view' in task.views, never raises.

    `module` is the imported submission (anything with a `config` attribute). Returns error strings.
    """
    errors: list[str] = []
    specs = list(specs) if specs else default_specs()

    def short(s: TaskSpec) -> str:
        return (f"TaskSpec(regime={s.regime}, n_channels={s.n_channels}, context_length={s.context_length}, "
                f"horizon={s.horizon})")

    def one(spec: TaskSpec, twice: bool) -> None:
        try:
            a = _call_config(module, spec)
            text = json.dumps(a, sort_keys=True, allow_nan=False)
        except Exception as e:  # noqa: BLE001
            errors.append(f"config({short(spec)}) failed: {type(e).__name__}: {e}")
            return
        if len(text.encode()) > MAX_CONFIG_JSON_BYTES:
            errors.append(f"config({short(spec)}) output is {len(text)} bytes (limit 16 KB)")
        if a.get("view") not in spec.views:
            errors.append(f"config({short(spec)})['view'] = {a.get('view')!r}, must be one of {list(spec.views)}")
        if twice:
            try:
                b = json.dumps(_call_config(module, spec), sort_keys=True, allow_nan=False)
            except Exception as e:  # noqa: BLE001
                errors.append(f"config({short(spec)}) failed on the second call: {e}")
                return
            if b != text:
                errors.append(f"config({short(spec)}) is not deterministic (two calls differ)")

    if not callable(getattr(module, "config", None)):
        return ["submission has no callable config()"]
    for s in specs:
        one(s, twice=True)
        if perturb:
            for p in perturbed_specs(s):
                one(p, twice=False)
    # keep the messages readable: one line per distinct message
    return list(dict.fromkeys(errors))


def count_params(model) -> int:
    """Number of distinct parameters (shared tensors counted once). Works on meta-device models."""
    seen, n = set(), 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            n += p.numel()
    return n


def check_param_cap(module, specs: list[TaskSpec] | None = None, cap: int = PARAM_CAP) -> tuple[dict, list[str]]:
    """Build the model for each spec (meta device when possible) and check the parameter cap.

    Returns ({spec description: params}, errors).
    """
    import torch

    counts, errors = {}, []
    for spec in specs or default_specs():
        key = f"{spec.regime}/C={spec.n_channels}/L={spec.context_length}/H={spec.horizon}"
        try:
            cfg = module.config(spec)
            try:
                with torch.device("meta"):
                    model = module.build_model(cfg, spec)
            except Exception:  # noqa: BLE001 - some layers cannot be built on meta
                model = module.build_model(cfg, spec)
            n = count_params(model)
        except Exception as e:  # noqa: BLE001
            errors.append(f"build_model failed for {key}: {type(e).__name__}: {e}")
            continue
        counts[key] = n
        if n > cap:
            errors.append(f"{key}: {n / 1e6:.2f} M parameters, over the {cap / 1e6:.0f} M cap")
    return counts, errors


def hook_signature_errors(module) -> list[str]:
    """Runtime arity check of the hooks present on an imported submission."""
    errs = []
    for hook, arity in HOOK_ARITY.items():
        fn = getattr(module, hook, None)
        if fn is None:
            if hook in ("build_model", "config"):
                errs.append(f"missing required function {hook}()")
            continue
        try:
            sig = inspect.signature(fn)
            sig.bind(*range(arity))
        except TypeError:
            errs.append(f"{hook}() cannot be called with {arity} positional arguments")
        except ValueError:
            pass
    return errs


def _load_module(code_dir: Path):
    """Import submission/model.py (through tsarena.submission when the loop provides it)."""
    try:
        from .submission import load_submission  # provided by the loop part

        return load_submission(code_dir)
    except ImportError:
        import importlib.util
        import sys

        path = Path(code_dir) / "submission" / "model.py"
        spec = importlib.util.spec_from_file_location("submission_model", path)
        mod = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(path.parent))
        try:
            spec.loader.exec_module(mod)
        finally:
            sys.path.remove(str(path.parent))
        return mod


def validate_runtime(code_dir, specs: list[TaskSpec] | None = None) -> Report:
    """Import the submission and run the runtime checks: hook arity, config purity, parameter cap, card match."""
    from .design_card import card_consistency, load_card

    rep = Report()
    try:
        mod = _load_module(Path(code_dir))
    except Exception as e:  # noqa: BLE001
        rep.error(f"cannot import submission/model.py: {type(e).__name__}: {e}")
        return rep
    for e in hook_signature_errors(mod):
        rep.error(e)
    if not rep.ok:
        return rep
    specs = list(specs) if specs else default_specs()
    for e in check_config_purity(mod, specs):
        rep.error(e)
    counts, errs = check_param_cap(mod, specs)
    for e in errs:
        rep.error(e)
    views, measured = {}, {}
    for s in specs:
        try:
            views.setdefault(s.regime, mod.config(s).get("view"))
        except Exception:  # noqa: BLE001 - reported by check_config_purity
            pass
    for key, n in counts.items():
        regime = key.split("/")[0]
        measured[regime] = max(measured.get(regime, 0), n)
    card_path = Path(code_dir) / "submission" / "design_card.yaml"
    if card_path.is_file():
        try:
            for w in card_consistency(load_card(card_path), views, getattr(mod, "synthetic_batches", None) is not None, measured):
                rep.warn(f"design card: {w}")
        except Exception:  # noqa: BLE001 - schema errors are reported by validate_submission
            pass
    return rep


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="tsarena validate", description="Check a submission against the public rules.")
    ap.add_argument("code_dir", nargs="?", default=".")
    ap.add_argument("--static-only", action="store_true", help="skip the checks that import the submission")
    a = ap.parse_args(argv)
    from .update import notice

    notice()  # one line on stderr if a newer kit is out (git clones only)
    rep = validate_submission(a.code_dir)
    if rep.ok and not a.static_only:
        rep.extend(validate_runtime(a.code_dir))
    print(rep.format())
    return 0 if rep.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
