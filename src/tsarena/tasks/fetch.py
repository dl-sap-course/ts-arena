"""Download the original public files (never a redistributed copy) and check their sha256.

Layout: `<raw_dir>/<name>/<file>`. `fetch(names, raw_dir, from_dir=None)` downloads with urllib,
or, with `from_dir`, links (or copies) local files found under `from_dir` instead. A file with a
known sha256 is accepted only if it matches.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import urllib.request
from pathlib import Path

PHYSIONET = "https://physionet.org/files/challenge-2012/1.0.0/"
ETT = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/"
GRU_ODE = ("https://raw.githubusercontent.com/edebrouwer/gru_ode_bayes/"
           "ddd0b34e884dbee1c09b6a3927d1e9ab10443af8/gru_ode_bayes/datasets/Climate/")
MPI_BGC = "https://www.bgc-jena.mpg.de/wetter/data/"
UCI_196 = "https://archive.ics.uci.edu/static/public/196/localization+data+for+person+activity.zip"

# name -> dict(licence, licence_url, attribution, local (subdirs searched under from_dir), files)
# files: list of (file name, url, sha256 or None)
MANIFEST: dict[str, dict] = {
    "physionet2012": {
        "licence": "ODC-By-1.0",
        "licence_url": "https://physionet.org/content/challenge-2012/1.0.0/",
        "attribution": "Silva et al., PhysioNet/CinC Challenge 2012; Goldberger et al., PhysioNet (2000)",
        "local": ["physionet2012"],
        "files": [
            ("set-a.tar.gz", PHYSIONET + "set-a.tar.gz", "8cb250f179cd0952b4b9ebcf8954b63d70383131670fac1cfee13deaa13ca920"),
            ("set-b.tar.gz", PHYSIONET + "set-b.tar.gz", "b1637a2a423a8e76f8f087896cfc5fdf28f88519e1f4e874fbda69b2a64dac30"),
            ("set-c.tar.gz", PHYSIONET + "set-c.tar.gz", "a4a56b95bcee4d50a3874fe298bf2998f2ed0dd98a676579573dc10419329ee1"),
            ("Outcomes-a.txt", PHYSIONET + "Outcomes-a.txt", "2613ea60ccda29f87571a7d6b09ad130858a8ccd66325bd073365925026883c2"),
            ("Outcomes-b.txt", PHYSIONET + "Outcomes-b.txt", "1305f29734da374a809483229a99f33a9230aa8d4fa74b1a2d6ad788136423d5"),
            ("Outcomes-c.txt", PHYSIONET + "Outcomes-c.txt", "0b32dcb7753c0f18f2f5fde498a28618b8879c5e527ce0dae8ad120dd7e205c9"),
        ],
    },
    "ushcn": {
        "licence": "MIT",
        "licence_url": "https://github.com/edebrouwer/gru_ode_bayes/blob/master/LICENSE",
        "attribution": "De Brouwer et al., GRU-ODE-Bayes (NeurIPS 2019), preprocessing of NOAA USHCN daily data",
        "local": ["ushcn_debrouwer", "ushcn"],
        "files": [
            ("small_chunked_sporadic.csv", GRU_ODE + "small_chunked_sporadic.csv",
             "671eb8d121522e98891c84197742a6c9e9bb5015e42b328a93ebdf2cfd393ecf"),
        ],
    },
    "human_activity": {
        "licence": "CC-BY-4.0",
        "licence_url": "https://archive.ics.uci.edu/dataset/196/localization+data+for+person+activity",
        "attribution": "Kaluza et al., Localization Data for Person Activity, UCI Machine Learning Repository #196",
        "local": ["human_activity"],
        "files": [
            ("localization_person_activity.zip", UCI_196,
             "6660124b4d1fd98963c56a6804bbb0ca0c5ee12edc9b772c8a867148af20d0da"),
        ],
    },
    "ett": {
        "licence": "CC-BY-ND-4.0",
        "licence_url": "https://github.com/zhouhaoyi/ETDataset/blob/main/LICENSE",
        "attribution": "Zhou et al., Informer (AAAI 2021), ETDataset",
        "local": ["regular/ett", "ett"],
        "files": [
            ("ETTh1.csv", ETT + "ETTh1.csv", "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"),
            ("ETTh2.csv", ETT + "ETTh2.csv", "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b"),
            ("ETTm1.csv", ETT + "ETTm1.csv", "6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e"),
        ],
    },
    "weather": {
        "licence": "CC-BY-4.0",
        "licence_url": "https://www.bgc-jena.mpg.de/wetter/weather_data.html",
        "attribution": "Max Planck Institute for Biogeochemistry, weather station on the roof (2020)",
        "local": ["regular/weather", "weather"],
        "files": [
            ("mpi_roof_2020a.zip", MPI_BGC + "mpi_roof_2020a.zip",
             "6a0be0552a2a26a04c3b41a5281d4a55ae251d4c65ce630971a8662f43b31f9f"),
            ("mpi_roof_2020b.zip", MPI_BGC + "mpi_roof_2020b.zip",
             "c37eca910ee2803b17b8c587f3194bc7625abf994576c50f32538dd7cb65ac77"),
        ],
        # Accepted instead of the zips when only a local TSL copy exists (same values; see ltsf.weather_frame).
        "alternative": [("weather.csv", None, "34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63")],
    },
}

PUBLIC_SOURCES = tuple(MANIFEST)


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _check(path: Path, expected: str | None) -> None:
    if expected is not None and sha256(path) != expected:
        raise ValueError(f"sha256 mismatch for {path} (expected {expected[:12]}...)")


def download(url: str, dest: Path, expected: str | None = None, timeout: float = 60.0) -> Path:
    """Download url to dest through a temporary .part file; verify sha256 before the rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "tsarena-fetch/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    try:
        _check(part, expected)
    except ValueError:
        part.unlink(missing_ok=True)
        raise
    part.replace(dest)
    return dest


def _find_local(from_dir: Path, subdirs: list[str], fname: str) -> Path | None:
    for sub in [*subdirs, ""]:
        p = from_dir / sub / fname
        if p.is_file():
            return p
    return None


def _link(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    try:
        os.symlink(src.resolve(), dest)
    except OSError:
        shutil.copy2(src, dest)


def fetch(names=None, raw_dir=None, from_dir=None, *, verify: bool = True, downloader=download) -> dict:
    """Make the original files of `names` (default: all) available under raw_dir/<name>/.
    Existing files with a matching sha256 are kept. Returns {name: directory}."""
    names = list(PUBLIC_SOURCES if names is None else ([names] if isinstance(names, str) else names))
    raw_dir = Path(raw_dir or os.environ.get("TSARENA_DATA", Path.home() / ".cache" / "tsarena" / "raw"))
    out = {}
    for n in names:
        if n not in MANIFEST:
            raise KeyError(f"unknown source {n!r}; known: {', '.join(MANIFEST)}")
        m, d = MANIFEST[n], raw_dir / n
        files = m["files"]
        if from_dir is not None and "alternative" in m:
            have = all(_find_local(Path(from_dir), m["local"], f) for f, _, _ in files)
            if not have and all(_find_local(Path(from_dir), m["local"], f) for f, _, _ in m["alternative"]):
                files = m["alternative"]
        for fname, url, sha in files:
            dest = d / fname
            if dest.exists():
                try:
                    if verify:
                        _check(dest, sha)
                    continue
                except ValueError:
                    dest.unlink()
            if from_dir is not None:
                src = _find_local(Path(from_dir), m["local"], fname)
                if src is None:
                    raise FileNotFoundError(f"{fname} ({n}) not found under {from_dir}")
                if verify:
                    _check(src, sha)
                _link(src, dest)
            else:
                if url is None:
                    raise FileNotFoundError(f"{fname} ({n}) has no download URL")
                print(f"[tsarena] {n}: {fname} ({m['licence']}, {m['licence_url']})", file=sys.stderr)
                downloader(url, dest, sha)
        out[n] = d
    return out
