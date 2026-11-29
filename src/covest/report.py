"""Joins labels and metrics downstream of both: 9.9 forbids `covest.backtest` from importing the
regime module or reading `regimes.csv`, and the regime module from importing any strategy module.

Nothing here ranks or orders a metric (T7.10).
"""

import numpy as np
import pandas as pd

from covest import regimes
from covest.backtest import MONTHS_PER_YEAR, _nanmean

GROUP = ["universe", "variant", "estimator", "constraint"]

# 9.13: T7.11's "names its standard error" is the within-subset standard error of the mean
SUBSETS = ("all", *regimes.STRESS, "calm")


def _one(frame: pd.DataFrame, subset: str) -> dict:
    excess = frame["return_excess"].to_numpy(dtype=float)
    n = excess.size
    sd = float(np.std(excess, ddof=1)) if n > 1 else float("nan")
    return {
        "subset": subset,
        "n_months": n,
        "comparison_admissible": n >= regimes.MIN_MONTHS_FOR_COMPARISON,
        "mean_excess_monthly": float(excess.mean()) if n else float("nan"),
        "se_mean_excess_monthly": sd / np.sqrt(n) if n > 1 else float("nan"),
        "sd_ann_excess": sd * np.sqrt(MONTHS_PER_YEAR) if n > 1 else float("nan"),
        "sharpe_ann": (
            float(excess.mean() / sd * np.sqrt(MONTHS_PER_YEAR)) if n > 1 and sd > 0 else float("nan")
        ),
        "turnover_mean": _nanmean(frame["turnover"].to_numpy(dtype=float)),
    }


def metrics_by_regime(per_date: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Metrics per (strategy, subset), with each subset's month count and standard error (T7.11).

    `labels` is the regime frame indexed by month. Months the labeller left unlabelled are excluded
    from every subset including "all", so that the subsets of one row still sum to it.
    """
    labels = labels.copy()
    labels.index = labels.index.astype(str)
    usable = labels[labels["labelled"]]
    joined = per_date[per_date["date"].isin(usable.index)].copy()

    rows = []
    for keys, frame in joined.groupby(GROUP, sort=True):
        key = dict(zip(GROUP, keys))
        for subset in SUBSETS:
            if subset == "all":
                sub = frame
            else:
                dates = usable.index[usable[subset]]
                sub = frame[frame["date"].isin(dates)]
            if not len(sub):
                continue
            rows.append({**key, **_one(sub, subset)})
    return pd.DataFrame(rows)


def comparison_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """Centred against uncentred, side by side, on the columns of 9.7.

    The one permitted sensitivity table: 49 industries, all admitted months, every strategy.
    """
    columns = [
        "sd_ann_excess",
        "sd_ann_net",
        "sharpe_ann",
        "turnover_mean",
        "gross_leverage_mean",
        "gross_leverage_max",
        "condition_number_median",
        "intensity_mean",
    ]
    wide = metrics.pivot_table(
        index=["universe", "estimator", "constraint"], columns="variant", values=columns, sort=True
    )
    wide.columns = [f"{metric}_{variant}" for metric, variant in wide.columns]
    out = wide.reset_index()
    for metric in columns:
        a, b = f"{metric}_centred", f"{metric}_uncentred"
        if a in out and b in out:
            out[f"{metric}_diff"] = out[a] - out[b]
    return out.sort_values(["universe", "estimator", "constraint"]).reset_index(drop=True)
