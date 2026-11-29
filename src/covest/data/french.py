"""Kenneth French Data Library loader (TARGETS.md T5), reading the recorded vintage.

The format facts it keys on are recorded in data/vintage/README.md and TARGETS.md section 7: a
naive read_csv raises on all three files, the missing code is spelled two ways, the value-weighted
header is space-padded while the equal-weighted one is not, and the factors file's monthly block
has no title.

The archives are not part of the repository (T5.1). They are looked for in the directory named by
COVEST_FRENCH_DIR, then in data/vintage/, and downloaded from French's library only when neither
holds them. A different hash stops the run, unless COVEST_ACCEPT_NEW_VINTAGE=1, which warns and
lets the observed hash through to the run's sidecar.
"""

import datetime
import hashlib
import os
import shutil
import tempfile
import urllib.request
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

VINTAGE = Path(__file__).resolve().parents[3] / "data" / "vintage"

# the download date in every recorded filename
DOWNLOADED = "2026-09-24"

LIBRARY = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
ENV_DIR = "COVEST_FRENCH_DIR"
ENV_ACCEPT = "COVEST_ACCEPT_NEW_VINTAGE"

# unique; the substring matches the annual block too
VW_MONTHLY = "  Average Value Weighted Returns -- Monthly"

# the factors file has no block title
FF3_HEADER = ",Mkt-RF,SMB,HML,RF"

# float compare: one file spells it -99.9900
MISSING_CODES = (-99.99, -999.0)

PERCENT = 100.0

ARCHIVES = {
    "industries": (
        "49_Industry_Portfolios_CSV_2026-09-24.zip",
        "49_Industry_Portfolios.csv",
        "b197eab1059757f3cfa2b92fd520197372237104d3d46a3000c8061e5066a302",
    ),
    "size_bm": (
        "100_Portfolios_10x10_CSV_2026-09-24.zip",
        "100_Portfolios_10x10.csv",
        "28f1530cc4073b62c4818de1a1c1f1d8d870947929777514c93e9176e6daea0e",
    ),
    "factors": (
        "F-F_Research_Data_Factors_CSV_2026-09-24.zip",
        "F-F_Research_Data_Factors.csv",
        "b840dba55d319f4818fc7300e65c52eff5f64870c8d495fa58ff5d4cd749f5eb",
    ),
}

HOW_TO_OBTAIN = (
    f"the French archives are not in the repository: set {ENV_DIR} to a directory holding them, "
    "place them in data/vintage/, or let an experiment script download them "
    "(data/vintage/README.md)"
)


def search_dirs() -> list[Path]:
    env = os.environ.get(ENV_DIR)
    return ([Path(env).expanduser()] if env else []) + [VINTAGE]


def remote_name(key: str) -> str:
    return ARCHIVES[key][0].replace(f"_{DOWNLOADED}", "")


def url(key: str) -> str:
    return LIBRARY + remote_name(key)


# The archive on disk, no download: the recorded file, else the newest later download
def locate(key: str) -> Path | None:
    name = ARCHIVES[key][0]
    stem = remote_name(key)[: -len(".zip")]
    for directory in search_dirs():
        if (directory / name).is_file():
            return directory / name
        later = sorted(directory.glob(f"{stem}_*.zip"))
        if later:
            return later[-1]
    return None


def vintage_present() -> bool:
    return all(locate(key) is not None for key in ARCHIVES)


# the recorded name if the bytes hash to it, else today's date
def download(key: str, into: Path) -> Path:
    name, _, expected = ARCHIVES[key]
    into.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url(key), headers={"User-Agent": "covest loader (urllib)"})
    with urllib.request.urlopen(request, timeout=120) as response, tempfile.NamedTemporaryFile(
        dir=into, suffix=".part", delete=False
    ) as tmp:
        shutil.copyfileobj(response, tmp)
        part = Path(tmp.name)
    stem = remote_name(key)[: -len(".zip")]
    today = datetime.date.today().isoformat()
    final = into / (name if sha256(part) == expected else f"{stem}_{today}.zip")
    part.replace(final)
    return final


def archive_path(key: str) -> Path:
    found = locate(key)
    return found if found is not None else download(key, search_dirs()[0])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def check(key: str, path: Path) -> str:
    name, _, expected = ARCHIVES[key]
    got = sha256(path)
    if got == expected:
        return got
    message = (
        f"{path.name}: sha256 {got}, expected {expected} for the recorded vintage {name}. "
        f"French revises the library monthly. Set {ENV_ACCEPT}=1 to run on this file anyway; "
        "the observed hash is then recorded in the run's sidecar"
    )
    if os.environ.get(ENV_ACCEPT) == "1":
        warnings.warn(message, RuntimeWarning, stacklevel=2)
        return got
    raise ValueError(message)


# T5.1; the observed hashes, for the sidecar
def verify_archives() -> dict[str, str]:
    return {key: check(key, archive_path(key)) for key in ARCHIVES}


def _lines(key: str) -> list[str]:
    _, csv_name, _ = ARCHIVES[key]
    path = archive_path(key)
    check(key, path)
    with zipfile.ZipFile(path) as zf:
        return zf.read(csv_name).decode("latin-1").splitlines()


# One block: its column header, then rows up to the first blank line
def _block(lines: list[str], header_at: int) -> tuple[list[str], list[list[str]]]:
    header = [c.strip() for c in lines[header_at].split(",")]
    rows = []
    for line in lines[header_at + 1 :]:
        if not line.strip():
            break
        rows.append(line.split(","))
    return header, rows


# Rows of a monthly block to a decimal-return frame indexed by month
def _to_frame(header: list[str], rows: list[list[str]]) -> pd.DataFrame:
    dates = [r[0].strip() for r in rows]
    values = np.array([[float(v) for v in r[1:]] for r in rows], dtype=float)
    frame = pd.DataFrame(values, index=pd.to_datetime(dates, format="%Y%m").to_period("M"),
                         columns=header[1:])
    for code in MISSING_CODES:
        frame = frame.mask(frame == code)
    return frame / PERCENT


def _load_portfolios(key: str) -> pd.DataFrame:
    lines = _lines(key)
    marks = [i for i, line in enumerate(lines) if line == VW_MONTHLY]
    if len(marks) != 1:
        raise ValueError(f"{key}: found {len(marks)} value-weighted monthly markers, expected 1")
    header, rows = _block(lines, marks[0] + 1)
    bad = [r[0].strip() for r in rows if len(r[0].strip()) != 6]
    if bad:
        raise ValueError(f"{key}: non-monthly dates in the value-weighted block, {bad[:3]}")
    return _to_frame(header, rows)


# Monthly value-weighted returns of the 49 industry portfolios, in decimals
def load_49_industries() -> pd.DataFrame:
    return _load_portfolios("industries")


# Monthly value-weighted returns of the 100 size and book-to-market portfolios
def load_100_size_bm() -> pd.DataFrame:
    return _load_portfolios("size_bm")


# The monthly Fama/French 3-factor block, in decimals: Mkt-RF, SMB, HML, RF
def load_factors() -> pd.DataFrame:
    lines = _lines("factors")
    marks = [i for i, line in enumerate(lines) if line.strip() == FF3_HEADER]
    if not marks:
        raise ValueError("factors: no Mkt-RF,SMB,HML,RF header found")
    header, rows = _block(lines, marks[0])
    bad = [r[0].strip() for r in rows if len(r[0].strip()) != 6]
    if bad:
        raise ValueError(f"factors: first header block holds non-monthly dates {bad[:3]}")
    return _to_frame(header, rows)


# Monthly risk-free rate from the Fama/French 3 Factors file, in decimals
def load_rf() -> pd.Series:
    return load_factors()["RF"]


def load_market_excess() -> pd.Series:
    """Monthly excess return on the market, Mkt-RF, in decimals.

    The only input to the regime rules of TARGETS.md 9.9. An excess return, not a market level;
    9.9's R2a and R2b are single-month thresholds and need no level.
    """
    return load_factors()["Mkt-RF"]


# Where the panel becomes complete, and what is still missing after it (T5.5, T5.6)
def coverage(frame: pd.DataFrame) -> dict:
    complete = frame.notna().all(axis=1)
    first_full = frame.index[complete.to_numpy().argmax()] if complete.any() else None
    after = frame.loc[first_full:] if first_full is not None else frame.iloc[:0]
    starts = frame.apply(lambda col: col.first_valid_index())
    return {
        "months": len(frame),
        "columns": frame.shape[1],
        "first_month": str(frame.index[0]),
        "last_month": str(frame.index[-1]),
        "missing_cells": int(frame.isna().to_numpy().sum()),
        "first_full_month": str(first_full) if first_full is not None else None,
        "binding_column": str(starts.idxmax()),
        "missing_after_first_full": int(after.isna().to_numpy().sum()),
    }
