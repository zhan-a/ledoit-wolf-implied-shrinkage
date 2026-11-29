"""Regime labels for TARGETS.md T7.11, rules in section 9.9.

Every mask is a function of the market series alone, so this module imports no strategy module and
`covest.backtest` does not import it. NBER recession months (R3) are not implemented; they need a
fourth archived vintage file.
"""

import numpy as np
import pandas as pd

# 9.9: R1's headline multiplier, with two sensitivities also reported
R1_MULTIPLIER = 1.5
R1_SENSITIVITIES = (1.25, 2.0)
SHORT_WINDOW = 12
LONG_WINDOW = 120

# R2a: a severe single month, on the market's own excess return
R2A_THRESHOLD = -0.10

# R2b: the tail, its threshold computed from the archived series
TAIL_FRACTION = 0.05

# T7.11: below this a subset is described but carries no comparison
MIN_MONTHS_FOR_COMPARISON = 24

STRESS = ("r1_high_vol", "r2a_severe", "r2b_tail")


def tail_threshold(market: pd.Series) -> tuple[float, int]:
    """R2b's c5: the ⌊0.05·n⌋-th smallest market month over the whole archived series.

    Computed from the whole vintage, so the threshold does not move with the evaluation window. Ties
    fall inside the mask, which compares with <=.
    """
    values = np.sort(market.dropna().to_numpy(dtype=float))
    n_ref = values.size
    k = int(np.floor(TAIL_FRACTION * n_ref))
    if k < 1:
        raise ValueError(f"series of {n_ref} months is too short for a {TAIL_FRACTION:.0%} tail")
    return float(values[k - 1]), n_ref


def label(market: pd.Series) -> pd.DataFrame:
    """One row per month: the three stress masks, the two sensitivities, and calm as the remainder.

    The trailing standard deviations end at t−1, so nothing about month t enters its own volatility
    label. R1 therefore begins 120 months into the series and is null before that; a month whose R1
    is undefined is unlabelled, not calm.
    """
    market = market.dropna().astype(float)
    c5, n_ref = tail_threshold(market)

    shifted = market.shift(1)
    s_short = shifted.rolling(SHORT_WINDOW).std(ddof=1)
    s_long = shifted.rolling(LONG_WINDOW).std(ddof=1)

    frame = pd.DataFrame({"mkt_excess": market, "s_short": s_short, "s_long": s_long})
    defined = frame["s_long"].notna() & frame["s_short"].notna()
    frame["r1_high_vol"] = defined & (frame["s_short"] >= R1_MULTIPLIER * frame["s_long"])
    for m in R1_SENSITIVITIES:
        frame[f"r1_high_vol_{str(m).replace('.', 'p')}"] = defined & (
            frame["s_short"] >= m * frame["s_long"]
        )
    frame["r2a_severe"] = frame["mkt_excess"] <= R2A_THRESHOLD
    frame["r2b_tail"] = frame["mkt_excess"] <= c5

    stress = frame[list(STRESS)].any(axis=1)
    frame["calm"] = defined & ~stress
    frame["labelled"] = defined
    frame.attrs["c5"] = c5
    frame.attrs["n_ref"] = n_ref
    frame.index.name = "date"
    return frame


# T7.11's gate: on labelled months, calm and the stress masks cover everything, and overlap nowhere
def partition_holds(frame: pd.DataFrame) -> bool:
    sub = frame[frame["labelled"]]
    stress = sub[list(STRESS)].any(axis=1)
    covers = bool((sub["calm"] | stress).all())
    disjoint = bool(not (sub["calm"] & stress).any())
    return covers and disjoint


# Month counts per subset, with the comparison flag T7.11 requires
def summary(frame: pd.DataFrame) -> pd.DataFrame:
    sub = frame[frame["labelled"]]
    rows = []
    for name in (*STRESS, "calm"):
        n = int(sub[name].sum())
        rows.append(
            {
                "subset": name,
                "n_months": n,
                "comparison_admissible": n >= MIN_MONTHS_FOR_COMPARISON,
            }
        )
    return pd.DataFrame(rows)


# What R2b's threshold is computed from, so the file is readable without this module
def provenance(frame: pd.DataFrame) -> dict:
    return {
        "rules": {
            "r1_high_vol": (
                f"trailing {SHORT_WINDOW}-month sd >= {R1_MULTIPLIER} x trailing {LONG_WINDOW}-month "
                "sd, ddof=1, both ending at t-1"
            ),
            "r2a_severe": f"market excess return at t <= {R2A_THRESHOLD}",
            "r2b_tail": (
                f"market excess return at t <= the floor({TAIL_FRACTION} x n)-th smallest month of "
                "the whole archived series, ties by <="
            ),
            "calm": "labelled months that are in none of the stress masks",
            "r3_nber": "DECLINED, recorded as future work; needs a fourth vintage file",
        },
        "c5": frame.attrs["c5"],
        "n_ref": frame.attrs["n_ref"],
        "r1_sensitivities": list(R1_SENSITIVITIES),
        "min_months_for_comparison": MIN_MONTHS_FOR_COMPARISON,
        "note": "masks are functions of the market series alone, never of any backtest output",
    }
