# data/derived/

Output of the repository's `experiments/` scripts; everything plotted comes from here. Read by the
plotting code, by the tests, and by `run_report.py`, `run_extension.py`, `run_mechanism.py` and
`run_mechanism_own.py`, which build on the backtest's output. Plotting code may not read
`data/vintage/`, the raw French archive, which belongs to the analysis step (enforced by
`tools/check_plotting.py`).

Each simulation file (`central_design.csv`, `figure8_grid.csv`, `figure9_grid.csv`,
`fixed_sigma_check.csv`) carries the seed and the grid it came from, so a figure traces to the
script and the parameters that produced it.

| File | Written by |
|---|---|
| `central_design.csv`, `figure8_grid.csv` | `experiments/run_central_design.py` |
| `figure9_grid.csv`, `fixed_sigma_check.csv` | `experiments/run_figure9.py` |
| `regimes.csv`, `regimes.sidecar.json` | `experiments/run_regimes.py` |
| `backtest_per_date.csv`, `backtest_per_asset.csv.gz`, `backtest_metrics.csv`, `backtest_skipped.csv`, `backtest.sidecar.json` | `experiments/run_backtest.py` |
| `backtest_regime_metrics.csv`, `backtest_comparison.csv` | `experiments/run_report.py` |
| `extension_per_date.csv`, `extension_summary.csv` | `experiments/run_extension.py` |
| `mechanism_row_sums.csv.gz`, `mechanism_per_date.csv`, `mechanism_by_asset.csv`, `mechanism_summary.csv` | `experiments/run_mechanism.py` |
| `mechanism_own_per_date.csv`, `mechanism_own_summary.csv` | `experiments/run_mechanism_own.py` |

## The backtest files

**Every number in them is INFRASTRUCTURE**, as the sentence in `backtest.sidecar.json` states:
"INFRASTRUCTURE: a free-data analogue of the published portfolio backtests, on portfolio-level
academic data with no transaction costs."

Keyed on `(universe, variant, estimator, constraint, date)`, with `asset` appended in the per-asset
file (TARGETS.md section 9). Both centring variants live in one file each, distinguished by
`variant`.

`backtest_per_date.csv` carries each strategy's `return_net` and `return_excess`, both outputs of
the backtest; their difference in any month is that month's risk-free rate, Kenneth French's `RF`,
which is therefore recoverable over the 565 evaluation months. The raw series are otherwise not
persisted ([data/vintage/README.md](../vintage/README.md)).

Two conventions:

- Written with `float_format="%.16e"` and **read back with
  `pandas.read_csv(..., float_precision="round_trip")`**, as `covest.backtest.read_csv` does.
  Pandas' default parser and its `"high"` parser are both lossy at the 17th significant digit,
  which matters for the multipliers the extension reads back at a 1e-6 scale.
- `backtest_per_asset.csv.gz` is gzipped with `mtime=0`, so its bytes carry no clock and T7.8's
  byte-for-byte determinism gate can pass.

`regimes.csv` is written by its own script, which imports no strategy module, and its labels were
fixed before any backtest metric was computed (TARGETS.md T7.11). It carries the labels and the two
trailing standard deviations of the market excess return; the series itself is Kenneth French's and
is not persisted ([data/vintage/README.md](../vintage/README.md)).

## The mechanism files

TARGETS.md section 10. They decompose the extension's coefficient over the industries and are built
on the backtest's multipliers, so the INFRASTRUCTURE sentence applies to them as well.
`mechanism_row_sums.csv.gz` holds g = (S − T)1 per window, target and industry, gzipped with
`mtime=0`, so that CI recomputes every column of the other three without French's data. The row
sums are statistics of each window's covariance matrix.

`mechanism_own_per_date.csv` and `mechanism_own_summary.csv` apply the same split to the own
shrinkage of the two estimators whose target is the identity. They were specified after the other
four had been computed and their results seen (TARGETS.md section 10.1), are built from the
stored tables alone, and the INFRASTRUCTURE sentence applies to them as well.
