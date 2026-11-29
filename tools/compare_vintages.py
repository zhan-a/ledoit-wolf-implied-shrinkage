"""Compare two copies of the French archives, and optionally two data/derived/ directories.

French revises the library in place every month, so a download made after 2026-09-24 is not the
recorded vintage. This tool measures how far it is from it, cell by cell, and how far the stored
tables move when the pipeline is rerun on it. The output is JSON on stdout; the run of 2026-10-26 is
recorded in data/vintage/download-2026-10-26.json and quoted from there.

    python tools/compare_vintages.py OLD_ARCHIVE_DIR NEW_ARCHIVE_DIR [OLD_DERIVED_DIR NEW_DERIVED_DIR]
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from covest import backtest
from covest.data import french

KEYS = {
    "regimes.csv": ["date"],
    "backtest_per_date.csv": list(backtest.KEY),
    "backtest_metrics.csv": ["universe", "variant", "estimator", "constraint"],
    "backtest_regime_metrics.csv": ["universe", "variant", "estimator", "constraint", "subset"],
    "backtest_comparison.csv": ["universe", "estimator", "constraint"],
    "extension_per_date.csv": [*backtest.KEY, "target"],
    "extension_summary.csv": ["variant", "estimator", "target"],
}


def _load_all(directory: Path) -> dict[str, pd.DataFrame]:
    os.environ[french.ENV_DIR] = str(directory)
    os.environ[french.ENV_ACCEPT] = "1"
    frames = {
        "industries": french.load_49_industries(),
        "size_bm": french.load_100_size_bm(),
        "factors": french.load_factors(),
    }
    hashes = {key: french.sha256(french.locate(key)) for key in french.ARCHIVES}
    first = {key: next(line for line in french._lines(key) if "CRSP" in line).strip() for key in frames}
    return frames, hashes, first


def compare_archives(old_dir: Path, new_dir: Path) -> dict:
    old, old_hashes, old_first = _load_all(old_dir)
    new, new_hashes, new_first = _load_all(new_dir)
    out = {}
    for key in old:
        a, b = old[key], new[key]
        common = a.index.intersection(b.index)
        cols = a.columns.intersection(b.columns)
        A, B = a.loc[common, cols], b.loc[common, cols]
        diff = (B - A).abs().where(~(A.isna() & B.isna()))
        values = diff.to_numpy()
        changed = diff > 0
        worst = None
        if changed.to_numpy().any():
            row, col = np.unravel_index(np.nanargmax(np.where(np.isnan(values), -1, values)), values.shape)
            worst = {"month": str(common[row]), "column": str(cols[col]),
                     "old": float(A.iat[row, col]), "new": float(B.iat[row, col])}
        out[key] = {
            "old_sha256": old_hashes[key],
            "new_sha256": new_hashes[key],
            "bytes_identical": old_hashes[key] == new_hashes[key],
            "old_first_line": old_first[key],
            "new_first_line": new_first[key],
            "old_span": [str(a.index[0]), str(a.index[-1])],
            "new_span": [str(b.index[0]), str(b.index[-1])],
            "columns_identical": list(a.columns) == list(b.columns),
            "common_months": int(len(common)),
            "months_added": [str(m) for m in b.index.difference(a.index)],
            "months_removed": [str(m) for m in a.index.difference(b.index)],
            "cells_compared": int(A.size),
            "cells_changed": int(changed.to_numpy().sum()),
            "missing_pattern_changes": int((A.isna() != B.isna()).to_numpy().sum()),
            "max_abs_diff": float(np.nanmax(values)) if changed.to_numpy().any() else 0.0,
            "worst_cell": worst,
        }
    return out


def compare_derived(old_dir: Path, new_dir: Path) -> dict:
    out = {}
    for name, keys in KEYS.items():
        a, b = backtest.read_csv(old_dir / name), backtest.read_csv(new_dir / name)
        a, b = a.set_index(keys).sort_index(), b.set_index(keys).sort_index()
        common = a.index.intersection(b.index)
        floats = [c for c in a.columns if a[c].dtype.kind == "f" and c in b.columns]
        per_col = {}
        for c in floats:
            x, y = a.loc[common, c].to_numpy(dtype=float), b.loc[common, c].to_numpy(dtype=float)
            finite = np.isfinite(x) & np.isfinite(y)
            per_col[c] = float(np.abs(x[finite] - y[finite]).max()) if finite.any() else 0.0
        others = [c for c in a.columns if c not in floats and c in b.columns]
        unequal = {c: int((a.loc[common, c].to_numpy() != b.loc[common, c].to_numpy()).sum()) for c in others}
        out[name] = {
            "rows_old": int(len(a)),
            "rows_new": int(len(b)),
            "rows_common": int(len(common)),
            "rows_added": int(len(b.index.difference(a.index))),
            "rows_removed": int(len(a.index.difference(b.index))),
            "max_abs_diff_by_column": per_col,
            "max_abs_diff": max(per_col.values()) if per_col else 0.0,
            "non_float_cells_unequal": {c: n for c, n in unequal.items() if n},
        }
    return out


def main() -> None:
    args = [Path(a) for a in sys.argv[1:]]
    if len(args) not in (2, 4):
        raise SystemExit(__doc__)
    report = {"archives": compare_archives(args[0], args[1])}
    if len(args) == 4:
        report["derived"] = compare_derived(args[2], args[3])
    json.dump(report, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
