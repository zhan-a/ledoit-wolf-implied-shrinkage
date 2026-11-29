# Regime tests, TARGETS.md T7.11 with the rules of 9.9, and its import isolation gates

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from covest import regimes
from covest.data import french

ROOT = Path(__file__).resolve().parents[1]

needs_vintage = pytest.mark.skipif(not french.vintage_present(), reason=french.HOW_TO_OBTAIN)


@pytest.fixture(scope="module")
def market():
    return french.load_market_excess()


@pytest.fixture(scope="module")
def labelled(market):
    return regimes.label(market)


@needs_vintage
def test_the_tail_threshold_is_computed_from_the_whole_archived_series(market, labelled):
    c5, n_ref = regimes.tail_threshold(market)
    assert n_ref == market.dropna().size
    k = int(np.floor(regimes.TAIL_FRACTION * n_ref))
    assert c5 == float(np.sort(market.dropna().to_numpy())[k - 1])
    # the <= comparison includes ties
    assert int((market <= c5).sum()) >= k


@needs_vintage
def test_the_tail_threshold_does_not_move_with_the_evaluation_span(market):
    # else the regime definition would depend on the backtest's window
    full, _ = regimes.tail_threshold(market)
    frame = regimes.label(market)
    assert frame.attrs["c5"] == full


@needs_vintage
def test_trailing_volatility_ends_before_the_month_it_labels(market):
    frame = regimes.label(market)
    idx = frame.index
    pos = 400
    t = idx[pos]
    hist = market.loc[: idx[pos - 1]]
    expected_short = float(hist.iloc[-regimes.SHORT_WINDOW :].std(ddof=1))
    expected_long = float(hist.iloc[-regimes.LONG_WINDOW :].std(ddof=1))
    assert frame.loc[t, "s_short"] == pytest.approx(expected_short, rel=1e-12)
    assert frame.loc[t, "s_long"] == pytest.approx(expected_long, rel=1e-12)


@needs_vintage
def test_r1_is_undefined_before_a_full_long_window(labelled):
    head = labelled.iloc[: regimes.LONG_WINDOW]
    assert not head["labelled"].any()
    assert not head["calm"].any(), "an unlabelled month must not default to calm"


@needs_vintage
def test_the_masks_partition_the_labelled_months(labelled):
    # T7.11's gate
    assert regimes.partition_holds(labelled)


@needs_vintage
def test_every_subset_is_reported_with_its_month_count_and_comparison_flag(labelled):
    s = regimes.summary(labelled).set_index("subset")
    assert set(s.index) == {*regimes.STRESS, "calm"}
    assert (s["n_months"] > 0).all()
    total = int(labelled["labelled"].sum())
    assert s.loc["calm", "n_months"] + int(labelled[labelled["labelled"]][list(regimes.STRESS)].any(axis=1).sum()) == total
    for name, row in s.iterrows():
        assert row["comparison_admissible"] == (row["n_months"] >= regimes.MIN_MONTHS_FOR_COMPARISON)


@needs_vintage
def test_the_severe_month_rule_is_the_printed_threshold(labelled):
    flagged = labelled[labelled["r2a_severe"]]
    assert (flagged["mkt_excess"] <= regimes.R2A_THRESHOLD).all()
    assert (labelled[~labelled["r2a_severe"]]["mkt_excess"] > regimes.R2A_THRESHOLD).all()
    assert len(flagged) > 0, "no severe month in a century would mean the threshold is wrong"


@needs_vintage
def test_the_severe_rule_is_nested_inside_the_tail_rule_on_this_vintage(labelled):
    # c5 = -0.0794, so -0.10 is the stricter cut and R2a implies R2b on this vintage; a later c5
    # below -0.10 flips it
    assert regimes.R2A_THRESHOLD <= labelled.attrs["c5"]
    assert not (labelled["r2a_severe"] & ~labelled["r2b_tail"]).any()
    assert int(labelled["r2a_severe"].sum()) < int(labelled["r2b_tail"].sum())


@needs_vintage
def test_the_severe_subset_is_below_the_comparison_floor_on_this_vintage(labelled):
    # 19 months, so T7.11 describes it and compares nothing on it
    s = regimes.summary(labelled).set_index("subset")
    assert s.loc["r2a_severe", "n_months"] == 19
    assert not s.loc["r2a_severe", "comparison_admissible"]


@needs_vintage
def test_the_sensitivity_masks_nest(labelled):
    strict = int(labelled["r1_high_vol_2p0"].sum())
    mid = int(labelled["r1_high_vol"].sum())
    loose = int(labelled["r1_high_vol_1p25"].sum())
    assert strict <= mid <= loose


def test_a_hand_built_series_labels_as_expected():
    rng = np.random.default_rng(3)
    months = pd.period_range("1990-01", periods=140, freq="M")
    values = rng.normal(0.0, 0.01, size=140)
    values[130:136] = [0.09, -0.09, 0.09, -0.09, 0.09, -0.09]
    values[138] = -0.25  # a crash, well past R2a
    series = pd.Series(values, index=months)
    frame = regimes.label(series)
    assert frame.loc[months[138], "r2a_severe"]
    assert frame.loc[months[138], "r2b_tail"]
    assert not frame.loc[months[138], "calm"]
    # the volatile stretch raises the trailing 12-month sd above 1.5x the long one, one month later
    assert frame.loc[months[131] : months[137], "r1_high_vol"].any()
    assert regimes.partition_holds(frame)


def test_no_month_is_both_calm_and_stressed_in_the_hand_case():
    series = pd.Series(np.full(130, 0.01), index=pd.period_range("1990-01", periods=130, freq="M"))
    series.iloc[125] = -0.5
    frame = regimes.label(series)
    assert regimes.partition_holds(frame)


def test_the_regime_module_imports_no_strategy_module():
    # 9.9's isolation gate, read off the source
    tree = ast.parse((ROOT / "src" / "covest" / "regimes.py").read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
            for alias in node.names:
                imported.add(f"{node.module}.{alias.name}")
        elif isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
    forbidden = {"covest.backtest", "covest.estimators", "covest.optimize", "covest.implied"}
    assert not (imported & forbidden), sorted(imported & forbidden)


def test_the_engine_does_not_import_the_regime_module():
    source = (ROOT / "src" / "covest" / "backtest.py").read_text()
    assert "regimes" not in source


@needs_vintage
def test_provenance_records_the_threshold_and_the_declined_rule(labelled):
    prov = regimes.provenance(labelled)
    assert prov["c5"] == labelled.attrs["c5"]
    assert "DECLINED" in prov["rules"]["r3_nber"]
    assert "never of any backtest output" in prov["note"]


def test_partition_holds_returns_false_when_the_partition_is_broken():
    base = pd.DataFrame(
        {"labelled": [True, True, True], "r1_high_vol": [True, False, False],
         "r2a_severe": [False, False, False], "r2b_tail": [False, False, False],
         "calm": [False, True, True]},
        index=["1990-01", "1990-02", "1990-03"],
    )
    assert regimes.partition_holds(base)

    overlapping = base.copy()
    overlapping.loc["1990-01", "calm"] = True
    assert not regimes.partition_holds(overlapping)

    uncovered = base.copy()
    uncovered.loc["1990-02", "calm"] = False
    assert not regimes.partition_holds(uncovered)


# R2b's `<=` is published in the sidecar; `<` must fail, since c5 is attained by some month
@needs_vintage
def test_the_tail_mask_includes_ties_as_documented():
    market = french.load_market_excess()
    frame = regimes.label(market)
    c5 = frame.attrs["c5"]
    at_threshold = frame["mkt_excess"] == c5
    assert at_threshold.any(), "c5 is an order statistic of the series, so it must be attained"
    assert frame.loc[at_threshold, "r2b_tail"].all(), "ties must be inside the mask, per `<=`"
    assert int(frame["r2b_tail"].sum()) > int((frame["mkt_excess"] < c5).sum())
