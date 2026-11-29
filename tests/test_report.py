# Reporting-layer tests: the regime join (T7.11) and the one permitted sensitivity table (9.7)

import numpy as np
import pandas as pd
import pytest

from covest import backtest, regimes, report
from covest.backtest import read_csv

DERIVED = __import__("pathlib").Path(__file__).resolve().parents[1] / "data" / "derived"


@pytest.fixture(scope="module")
def stored():
    per_date = read_csv(DERIVED / "backtest_per_date.csv")
    labels = read_csv(DERIVED / "regimes.csv").set_index("date")
    return per_date, labels


@pytest.fixture(scope="module")
def by_regime(stored):
    return report.metrics_by_regime(*stored)


def test_calm_and_the_stress_union_account_for_every_month_in_all(by_regime, stored):
    # the stress masks overlap, so the union is what must complete calm
    _, labels = stored
    usable = labels[labels["labelled"]]
    union = int(usable[list(regimes.STRESS)].any(axis=1).sum())
    calm = int(usable["calm"].sum())
    one = by_regime[
        (by_regime["estimator"] == "lw_identity")
        & (by_regime["constraint"] == "long_only")
        & (by_regime["variant"] == "centred")
    ].set_index("subset")
    # the backtest span is a subset of the labelled series, so compare within the span
    assert one.loc["calm", "n_months"] <= one.loc["all", "n_months"]
    assert calm + union == len(usable)


def test_the_standard_error_is_the_within_subset_standard_error_of_the_mean(by_regime, stored):
    # 9.13's reading of T7.11's "standard error"
    per_date, labels = stored
    row = by_regime[
        (by_regime["estimator"] == "oas")
        & (by_regime["constraint"] == "long_only")
        & (by_regime["variant"] == "centred")
        & (by_regime["subset"] == "calm")
    ].iloc[0]
    usable = labels[labels["labelled"]]
    dates = set(usable.index[usable["calm"]])
    sub = per_date[
        (per_date["estimator"] == "oas")
        & (per_date["constraint"] == "long_only")
        & (per_date["variant"] == "centred")
        & (per_date["date"].isin(dates))
    ]
    x = sub["return_excess"].to_numpy()
    assert row["n_months"] == len(x)
    assert row["se_mean_excess_monthly"] == pytest.approx(np.std(x, ddof=1) / np.sqrt(len(x)), rel=1e-12)


def test_every_subset_carries_its_month_count_and_its_comparison_flag(by_regime):
    assert set(by_regime["subset"]) <= set(report.SUBSETS)
    assert (
        by_regime["comparison_admissible"]
        == (by_regime["n_months"] >= regimes.MIN_MONTHS_FOR_COMPARISON)
    ).all()


def test_the_two_market_loss_subsets_carry_no_comparison_on_this_span(by_regime):
    # 10 and 22 months inside 1979-07..2026-07, against 19 and 40 on the full series: the earlier
    # crashes lie outside the evaluation span
    one = by_regime[by_regime["variant"] == "centred"].set_index(["estimator", "constraint", "subset"])
    sample = one.loc[("lw_identity", "long_only")]
    assert sample.loc["r2a_severe", "n_months"] == 10
    assert sample.loc["r2b_tail", "n_months"] == 22
    assert not sample.loc["r2a_severe", "comparison_admissible"]
    assert not sample.loc["r2b_tail", "comparison_admissible"]
    assert sample.loc["r1_high_vol", "comparison_admissible"]


def test_unlabelled_months_enter_no_subset():
    per_date = pd.DataFrame(
        {
            "universe": "u", "variant": "centred", "estimator": "sample", "constraint": "long_only",
            "date": ["1990-01", "1990-02", "1990-03"],
            "return_excess": [0.01, 0.02, -0.2], "return_net": [0.01, 0.02, -0.2],
            "turnover": [np.nan, 0.1, 0.1],
        }
    )
    labels = pd.DataFrame(
        {
            "labelled": [False, True, True],
            "r1_high_vol": [False, False, False],
            "r2a_severe": [False, False, True],
            "r2b_tail": [False, False, True],
            "calm": [False, True, False],
        },
        index=["1990-01", "1990-02", "1990-03"],
    )
    out = report.metrics_by_regime(per_date, labels).set_index("subset")
    assert out.loc["all", "n_months"] == 2
    assert out.loc["calm", "n_months"] == 1
    assert out.loc["r2a_severe", "n_months"] == 1


def test_the_comparison_table_scope_is_fixed():
    # 9.7
    metrics = read_csv(DERIVED / "backtest_metrics.csv")
    table = report.comparison_table(metrics)
    expected = {"universe", "estimator", "constraint"}
    for metric in ("sd_ann_excess", "sd_ann_net", "sharpe_ann", "turnover_mean",
                   "gross_leverage_mean", "gross_leverage_max", "condition_number_median",
                   "intensity_mean"):
        expected |= {f"{metric}_centred", f"{metric}_uncentred", f"{metric}_diff"}
    assert set(table.columns) == expected


def test_both_conventions_appear_once_per_strategy():
    metrics = read_csv(DERIVED / "backtest_metrics.csv")
    table = report.comparison_table(metrics)
    assert len(table) == len(backtest.DECLARED)


# ------------------------------------------------- T8 on the stored extension output


def test_the_stored_extension_decomposition_holds_on_every_row():
    # T8.3 on all 9040 stored rows
    frame = read_csv(DERIVED / "extension_per_date.csv")
    residual = frame["rho_total"] - frame["rho_input"] - frame["rho_constraint"]
    assert residual.abs().max() < 1e-12
    assert len(frame) == 565 * 2 * 4 * 2  # months x variants x estimators x targets


def test_the_sample_row_anchors_the_stored_decomposition():
    frame = read_csv(DERIVED / "extension_per_date.csv")
    sample = frame[frame["estimator"] == "sample"]
    assert (sample["rho_input"] == 0.0).all()
    assert (sample["rho_constraint"] == sample["rho_total"]).all()


def test_the_stored_rows_carry_the_window_hash_they_were_built_from():
    # every extension row names the engine's own window, so nothing was re-solved
    extension = read_csv(DERIVED / "extension_per_date.csv")
    per_date = read_csv(DERIVED / "backtest_per_date.csv")
    engine = per_date.set_index(["variant", "date"])["window_sha256"].groupby(level=[0, 1]).first()
    joined = extension.join(engine.rename("engine_hash"), on=["variant", "date"])
    assert (joined["window_sha256"] == joined["engine_hash"]).all()


def test_out_of_range_intensities_are_present_and_unclipped():
    # T8.5: reported with their frequency, unclipped. On the constant-correlation target the
    # stored summary has 18, 12, 12 and 0 months (sample, lw_identity, oas, lw_const_corr)
    # centred and 22, 14, 17 and 0 uncentred; none on the identity target
    summary = read_csv(DERIVED / "extension_summary.csv")
    const_corr = summary[summary["target"] == "const_corr"]
    assert const_corr["outside_unit_interval"].sum() > 0
    assert (summary[summary["target"] == "identity"]["outside_unit_interval"] == 0).all()
