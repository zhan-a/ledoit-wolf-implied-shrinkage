"""Backtest tests, one per criterion in TARGETS.md T7, with the mechanics of section 9.

No test here ranks or orders a metrics frame (T7.10, enforced by tools/check_no_ranking.py).
"""

import gzip
import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from covest import backtest
from covest.data import french
from covest.estimators import sample_cov
from covest.optimize import KKT_TOL

WINDOW = backtest.WINDOW

needs_vintage = pytest.mark.skipif(not french.vintage_present(), reason=french.HOW_TO_OBTAIN)


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(7)
    months = pd.period_range("1990-01", periods=200, freq="M")
    f = rng.standard_normal((200, 1)) * 0.04
    beta = rng.uniform(0.6, 1.4, size=(1, 6))
    noise = rng.standard_normal((200, 6)) * rng.uniform(0.02, 0.06, size=(1, 6))
    returns = pd.DataFrame(f @ beta + noise, index=months, columns=list("ABCDEF"))
    rf = pd.Series(rng.uniform(0.001, 0.004, size=200), index=months)
    return returns, rf


@pytest.fixture(scope="module")
def run(panel):
    returns, rf = panel
    return backtest.run_backtest(returns, rf, variant="centred")


# --------------------------------------------------------------------------- T7.1 no lookahead


def test_a_truncated_rerun_reproduces_the_row_for_that_month(panel):
    # T7.1
    returns, rf = panel
    full = backtest.run_backtest(returns, rf)["per_date"]
    dates = sorted(full["date"].unique())
    anchors = [dates[0], dates[1], *dates[20::20], dates[-2]]
    for t in anchors:
        cut = backtest.run_backtest(returns.loc[: pd.Period(t, freq="M")], rf)["per_date"]
        a = full[full["date"] == t].reset_index(drop=True)
        b = cut[cut["date"] == t].reset_index(drop=True)
        assert len(b) == len(a) > 0
        pd.testing.assert_frame_equal(a, b)


def test_month_t_returns_cannot_reach_the_weights(panel):
    # T7.1 with 9.2: perturbed, since a NaN changes admission
    returns, rf = panel
    t = returns.index[WINDOW + 5]
    moved = returns.copy()
    moved.loc[t] = moved.loc[t] + 0.25

    a = backtest.run_backtest(returns, rf)
    b = backtest.run_backtest(moved, rf)
    ra = a["per_date"][a["per_date"]["date"] == str(t)].set_index(["estimator", "constraint"])
    rb = b["per_date"][b["per_date"]["date"] == str(t)].set_index(["estimator", "constraint"])

    for col in ("window_sha256", "w_max", "w_min", "gross_leverage", "intensity", "condition_number"):
        pd.testing.assert_series_equal(ra[col], rb[col])
    assert (ra["return_net"] - rb["return_net"]).abs().max() > 1e-6


def test_the_risk_free_rate_of_month_t_cannot_reach_the_weights_or_the_net_return(panel):
    # T7.1: RF_t sits outside the window, so it may only move the excess return
    returns, rf = panel
    t = returns.index[WINDOW + 5]
    moved = rf.copy()
    moved.loc[t] = moved.loc[t] + 0.01

    a = backtest.run_backtest(returns, rf)["per_date"]
    b = backtest.run_backtest(returns, moved)["per_date"]
    ra = a[a["date"] == str(t)].set_index(["estimator", "constraint"])
    rb = b[b["date"] == str(t)].set_index(["estimator", "constraint"])
    pd.testing.assert_series_equal(ra["window_sha256"], rb["window_sha256"])
    pd.testing.assert_series_equal(ra["return_net"], rb["return_net"])
    assert np.allclose(ra["return_excess"] - rb["return_excess"], 0.01)


def test_a_missing_return_at_t_drops_that_asset_rather_than_producing_a_silent_nan(panel):
    # 9.2: the mechanism behind T7.4's no-NaN gate
    returns, rf = panel
    t = returns.index[WINDOW + 5]
    holed = returns.copy()
    holed.loc[t, "C"] = np.nan
    assert "C" not in backtest.admissible(holed, rf, t)
    rows = backtest.run_backtest(holed, rf)["per_date"]
    at_t = rows[rows["date"] == str(t)]
    assert (at_t["p_t"] == 5).all()
    assert at_t["return_net"].notna().all()
    per_asset = backtest.run_backtest(holed, rf)["per_asset"]
    assert "C" not in set(per_asset[per_asset["date"] == str(t)]["asset"])


def test_a_missing_risk_free_month_is_skipped_and_named(panel):
    returns, rf = panel
    t = returns.index[WINDOW + 5]
    holed = rf.copy()
    holed.loc[t] = np.nan
    res = backtest.run_backtest(returns, holed)
    assert str(t) not in set(res["per_date"]["date"])
    assert str(t) in set(res["skipped"]["date"])
    assert "risk-free" in res["skipped"].set_index("date").loc[str(t), "reason"]


def test_the_window_never_reaches_the_evaluation_month(panel):
    returns, rf = panel
    for pos in (WINDOW, WINDOW + 30, len(returns) - 1):
        t = returns.index[pos]
        window = returns.iloc[pos - WINDOW : pos]
        assert len(window) == WINDOW
        assert window.index[-1] < t
        assert window.index.equals(pd.period_range(window.index[0], periods=WINDOW, freq="M"))


# T7.1
def test_the_engines_own_window_assertions_are_negative_tested(panel):
    returns, _ = panel
    t = returns.index[WINDOW + 5]
    full = returns.index[:WINDOW]

    backtest.check_window(returns.index, t, full)

    with pytest.raises(ValueError, match="not 120"):
        backtest.check_window(returns.index, t, full[:-1])
    with pytest.raises(ValueError, match="not before t"):
        reaching = returns.index[WINDOW + 5 - WINDOW + 1 : WINDOW + 6]
        backtest.check_window(returns.index, t, reaching)
    with pytest.raises(ValueError, match="not a contiguous"):
        gapped = full.delete(3).append(pd.PeriodIndex([returns.index[WINDOW]], freq="M"))
        backtest.check_window(returns.index, t, gapped)


def test_build_window_refuses_a_window_with_holes(panel):
    returns, rf = panel
    holed = returns.iloc[:WINDOW].copy()
    holed.iloc[3, 2] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        backtest.build_window(holed, rf, "centred")


# ------------------------------------------------------------------- T7.2, T7.3 the one array


def test_every_estimator_at_one_date_sees_the_same_array(run):
    # T7.2: one array per (universe, variant, date), so a comparison stays an estimator comparison
    per_date = run["per_date"]
    counts = per_date.groupby("date")["window_sha256"].nunique()
    assert set(counts.unique()) == {1}


def test_the_two_variants_see_different_arrays(panel):
    returns, rf = panel
    a = backtest.run_backtest(returns, rf, variant="centred")["per_date"]
    b = backtest.run_backtest(returns, rf, variant="uncentred")["per_date"]
    merged = a.merge(b, on=["date", "estimator", "constraint"], suffixes=("_c", "_u"))
    assert (merged["window_sha256_c"] != merged["window_sha256_u"]).all()


def test_the_window_equals_an_independent_reconstruction(panel):
    # T7.3
    returns, rf = panel
    for pos in (WINDOW, WINDOW + 37, len(returns) - 1):
        t = returns.index[pos]
        cols = backtest.admissible(returns, rf, t)
        window = returns.iloc[pos - WINDOW : pos][cols]

        expected = window.to_numpy(dtype=float) - rf.iloc[pos - WINDOW : pos].to_numpy()[:, None]
        centred = expected - expected.mean(axis=0)
        np.testing.assert_allclose(backtest.build_window(window, rf, "centred"), centred, rtol=1e-14)
        np.testing.assert_allclose(backtest.build_window(window, rf, "uncentred"), expected, rtol=1e-14)

        Sigma, intensity, _ = backtest.estimate("sample", centred)
        np.testing.assert_allclose(Sigma, sample_cov(centred), rtol=1e-14)
        assert intensity == 0.0


def test_uncentred_minus_centred_is_the_outer_product_of_the_means(panel):
    # identifies which variant is which
    returns, rf = panel
    window = returns.iloc[:WINDOW]
    U = backtest.build_window(window, rf, "uncentred")
    C = backtest.build_window(window, rf, "centred")
    mu = U.mean(axis=0)
    np.testing.assert_allclose(sample_cov(U), sample_cov(C) + np.outer(mu, mu), atol=1e-18)


# ------------------------------------------------------------------ T7.4, T7.5 dates and set


def test_the_realised_strategy_set_equals_the_declared_set(run):
    # T7.4 against 9.3's DECLARED, which section 8 does not declare
    realised = set(map(tuple, run["per_date"][["estimator", "constraint"]].drop_duplicates().to_numpy()))
    assert realised == set(backtest.DECLARED)
    assert len(backtest.DECLARED) == 9


def test_every_strategy_carries_the_same_dates_and_no_nan_returns(run):
    per_date = run["per_date"]
    per_strategy = per_date.groupby(["estimator", "constraint"])["date"].apply(frozenset)
    assert per_strategy.nunique() == 1
    assert per_date["return_net"].notna().all()
    assert per_date["return_excess"].notna().all()


def test_the_first_evaluation_month_is_one_window_in(run, panel):
    returns, _ = panel
    assert run["per_date"]["date"].min() == str(returns.index[WINDOW])
    assert run["per_date"]["date"].nunique() == len(returns) - WINDOW


def test_admission_needs_p_min_columns(panel):
    # 9.2: below P_MIN the month is skipped for every strategy alike
    returns, rf = panel
    narrow = returns[["A", "B"]]
    res = backtest.run_backtest(narrow, rf)
    assert len(res["per_date"]) == 0
    assert len(res["skipped"]) == len(narrow) - WINDOW
    assert res["skipped"]["reason"].str.contains("admissible columns").all()


def test_a_zero_variance_column_is_not_admitted(panel):
    returns, rf = panel
    flat = returns.copy()
    t = returns.index[WINDOW + 2]
    flat.iloc[: WINDOW + 3, flat.columns.get_loc("B")] = 0.05
    assert "B" not in backtest.admissible(flat, rf, t)


# ------------------------------------------------------------------------ T7.6 metrics, 9.4


def test_the_sharpe_identity_holds_on_the_real_rows(run):
    # T7.6: the identity fails if the mean is annualised by sqrt(12) or the bases are mixed
    m = backtest.metrics(run["per_date"])
    per_date = run["per_date"]
    for _, row in m.iterrows():
        sub = per_date[
            (per_date["estimator"] == row["estimator"]) & (per_date["constraint"] == row["constraint"])
        ]
        lhs = row["sharpe_ann"] * row["sd_ann_excess"]
        rhs = 12 * sub["return_excess"].mean()
        assert lhs == pytest.approx(rhs, rel=1e-12)


def test_metrics_hand_computed_five_numbers_pin_ddof_and_the_root_twelve():
    # T7.6's hand fixture
    excess = np.array([0.01, -0.02, 0.03, 0.00, 0.01])
    frame = pd.DataFrame(
        {
            "universe": "u", "variant": "centred", "estimator": "sample", "constraint": "long_only",
            "date": [f"1990-0{i + 1}" for i in range(5)],
            "return_excess": excess, "return_net": excess + 0.002,
            "turnover": [np.nan, 0.1, 0.1, 0.1, 0.1],
            "intensity": 0.0, "condition_number": 1.0, "gross_leverage": 1.0, "w_max": 0.5,
        }
    )
    m = backtest.metrics(frame).iloc[0]
    sd1 = float(np.std(excess, ddof=1))
    assert m["sd_ann_excess"] == pytest.approx(sd1 * np.sqrt(12), rel=1e-14)
    assert m["sharpe_ann"] == pytest.approx(excess.mean() / sd1 * np.sqrt(12), rel=1e-14)
    # ddof=0 would be a different number, so the assertion above checks ddof=1
    assert m["sd_ann_excess"] != pytest.approx(float(np.std(excess, ddof=0)) * np.sqrt(12), rel=1e-6)
    # the mean over n_dates - 1, the first rebalance excluded
    assert m["turnover_mean"] == pytest.approx(0.1, rel=1e-14)
    assert m["n_months"] == 5


def test_a_constant_return_series_has_zero_standard_deviation():
    frame = pd.DataFrame(
        {
            "universe": "u", "variant": "centred", "estimator": "sample", "constraint": "long_only",
            "date": [f"1990-0{i + 1}" for i in range(4)],
            "return_excess": 0.01, "return_net": 0.01, "turnover": 0.0,
            "intensity": 0.0, "condition_number": 1.0, "gross_leverage": 1.0, "w_max": 0.25,
        }
    )
    m = backtest.metrics(frame).iloc[0]
    assert m["sd_ann_excess"] == 0.0
    assert m["sd_ann_net"] == 0.0


# ------------------------------------------------------------------------- 9.5 turnover


def test_buy_and_hold_has_exactly_zero_turnover():
    # 9.5's first hand fixture
    w = pd.Series([0.5, 0.3, 0.2], index=list("ABC"))
    r = pd.Series([0.10, -0.05, 0.02], index=list("ABC"))
    port = float(w @ r)
    drifted = backtest.drifted_weights(w, r, port)
    assert drifted.sum() == pytest.approx(1.0, abs=1e-15)
    assert backtest.turnover(w, r, port, drifted) == pytest.approx(0.0, abs=1e-15)


def test_equal_weight_turnover_matches_its_closed_form():
    # 9.5's second fixture
    n = 4
    w = pd.Series(np.full(n, 1 / n), index=list("ABCD"))
    r = pd.Series([0.10, -0.05, 0.02, 0.08], index=list("ABCD"))
    port = float(w @ r)
    target = pd.Series(np.full(n, 1 / n), index=list("ABCD"))
    expected = 0.5 * float(np.abs((1 + r) / (1 + port) - 1).sum()) / n
    assert backtest.turnover(w, r, port, target) == pytest.approx(expected, rel=1e-14)


def test_an_asset_dropped_at_t_contributes_its_full_drifted_weight():
    # 9.5's third fixture
    w = pd.Series([0.5, 0.5], index=["A", "B"])
    r = pd.Series([0.0, 0.0], index=["A", "B"])
    w_now = pd.Series([1.0], index=["A"])
    got = backtest.turnover(w, r, 0.0, w_now)
    assert got == pytest.approx(0.5, rel=1e-14)


def test_a_total_loss_raises_rather_than_dividing_by_zero():
    # 9.5: a non-positive drift denominator and a -100% return are the same event
    w = pd.Series([1.0], index=["A"])
    r = pd.Series([-1.0], index=["A"])
    with pytest.raises(ValueError, match="below -100"):
        backtest.turnover(w, r, -1.0, w)


# ---------------------------------------------------------------- T7.7, 9.6 invariants


def test_long_only_rows_satisfy_their_invariants(run):
    per_date = run["per_date"]
    lo = per_date[per_date["constraint"] == "long_only"]
    assert (lo["w_min"] >= -KKT_TOL).all()
    assert (lo["gross_leverage"] <= 1.0 + (2 * 6 + 1) * KKT_TOL).all()


def test_the_leverage_bound_is_long_onlys_and_unconstrained_rows_are_free(run):
    # 9.6: bounding the unconstrained row would gate away the subject
    per_date = run["per_date"]
    un = per_date[per_date["constraint"] == "unconstrained"]
    assert un["gross_leverage"].max() > 1.0 + 1e-3, "no leverage anywhere means no test here"
    backtest._check_weights("unconstrained", np.array([3.0, -2.0]), 2)


def test_a_violating_weight_vector_is_rejected():
    with pytest.raises(ValueError, match="below"):
        backtest._check_weights("long_only", np.array([1.5, -0.5]), 2)
    with pytest.raises(ValueError, match="budget"):
        backtest._check_weights("long_only", np.array([0.5, 0.2]), 2)
    with pytest.raises(ValueError, match="budget"):
        backtest._check_weights("unconstrained", np.array([0.5, 0.2]), 2)


def test_conditioning_gates_lambda_min_before_recording_kappa():
    # 9.6: T6.6's guard, scoped to what the engine hands the optimizer
    lo, hi, kappa = backtest._conditioning(np.diag([1.0, 4.0]))
    assert (lo, hi) == (1.0, 4.0) and kappa == 4.0
    with pytest.raises(ValueError, match="min eigenvalue"):
        backtest._conditioning(np.array([[1.0, 1.0], [1.0, 1.0]]))


# ------------------------------------------------------------- T7.9 the persisted multipliers


def test_multipliers_are_persisted_for_long_only_rows_only(run):
    per_asset = run["per_asset"]
    assert set(per_asset["constraint"].unique()) == {"long_only"}
    assert per_asset["lam"].notna().all()
    assert per_asset["w_upper"].isna().all()
    n_dates = run["per_date"]["date"].nunique()
    assert len(per_asset) == n_dates * len(backtest.ESTIMATORS) * 6


def test_the_active_set_is_read_from_the_weights_not_from_lambda(run):
    # 9.8: from lambda it would be true by construction, and a permuted lambda would pass
    per_asset = run["per_asset"]
    assert (per_asset["active"] == (per_asset["w"] <= KKT_TOL)).all()
    assert per_asset["active"].any(), "nothing binds anywhere, so this test is vacuous"


def test_complementary_slackness_holds_on_every_persisted_row(run):
    per_asset = run["per_asset"]
    assert (per_asset["lam"] * per_asset["w"]).abs().max() < KKT_TOL
    assert per_asset["lam"].min() >= -KKT_TOL


def test_the_write_time_gates_are_reachable():
    # 9.8
    with pytest.raises(ValueError, match="length mismatch"):
        backtest._check_multipliers(np.zeros(3), np.zeros(2), 2, 1.0, "lw_identity")
    with pytest.raises(ValueError, match="slackness"):
        backtest._check_multipliers(np.array([1.0, 0.0]), np.array([1.0, 0.0]), 2, 1.0, "lw_identity")
    with pytest.raises(ValueError, match="multiplier"):
        backtest._check_multipliers(np.array([-1.0, 0.0]), np.array([0.0, 1.0]), 2, 1.0, "lw_identity")
    with pytest.raises(ValueError, match="non-degeneracy"):
        backtest._check_multipliers(np.zeros(2), np.array([0.5, 0.5]), 2, 0.0, "lw_const_corr")


def test_the_non_degeneracy_quantity_is_recorded_and_positive(run):
    per_date = run["per_date"]
    for name in ("lw_identity", "lw_const_corr", "oas"):
        sub = per_date[per_date["estimator"] == name]
        assert (sub["non_degeneracy"] > 0).all(), name
    # the sample row has no target, so it has no such quantity
    assert per_date[per_date["estimator"] == "sample"]["non_degeneracy"].isna().all()


# ---------------------------------------------------------------------- T7.8 determinism


def test_serialisation_is_byte_identical_across_runs(panel):
    returns, rf = panel
    a = backtest.run_backtest(returns, rf)
    b = backtest.run_backtest(returns, rf)
    for name in ("per_date", "per_asset", "skipped"):
        sort_on = backtest.KEY if name != "skipped" else ("date",)
        assert backtest.to_csv_bytes(a[name], sort_on) == backtest.to_csv_bytes(b[name], sort_on)


def test_the_float_format_round_trips_exactly(run):
    # %.16e, so a stored file loses nothing T8 needs to read back
    original = run["per_asset"]["lam"].to_numpy()
    text = backtest.to_csv_bytes(run["per_asset"]).decode()
    import io

    back = backtest.read_csv(io.StringIO(text))["lam"].to_numpy()
    # the default reader is lossy at the 17th digit
    lossy = pd.read_csv(io.StringIO(text))["lam"].to_numpy()
    reordered = run["per_asset"].sort_values(list(backtest.KEY), kind="mergesort")["lam"].to_numpy()
    np.testing.assert_array_equal(back, reordered)
    assert original.shape == back.shape
    assert not np.array_equal(lossy, reordered), "if the default reader is exact, drop round_trip"


def test_gzip_output_carries_no_timestamp(run):
    import covest.backtest as bt

    a = gzip.compress(bt.to_csv_bytes(run["per_asset"]), mtime=0)
    b = gzip.compress(bt.to_csv_bytes(run["per_asset"]), mtime=0)
    assert a == b
    assert gzip.decompress(a) == bt.to_csv_bytes(run["per_asset"])


def test_the_sidecar_carries_the_infrastructure_sentence(run):
    side = backtest.sidecar(run, "centred", {"industries": "abc"})
    assert "INFRASTRUCTURE" in side["label"]
    assert "free-data analogue" in side["label"]
    assert side["key_tuple"] == list(backtest.KEY)
    assert side["vintage_sha256"] == {"industries": "abc"}
    assert side["n_skipped"] == 0


# ------------------------------------------------------------------- the real vintage, C4


@needs_vintage
def test_the_real_span_starts_where_coverage_says_it_does():
    # C4
    ind = french.load_49_industries()
    rf = french.load_rf()
    start = french.coverage(ind)["first_full_month"]
    assert start == "1969-07"
    panel = ind.loc[start:]
    t_first = panel.index[WINDOW]
    assert str(t_first) == "1979-07"
    assert len(backtest.admissible(panel, rf, t_first)) == 49


def test_a_survivorship_filter_in_admission_would_be_caught():
    """Admitting an asset at t only if present at t and in every later month passes every other
    fixture, since none has a hole after t; this panel has one.
    """
    rng = np.random.default_rng(31)
    months = pd.period_range("1990-01", periods=WINDOW + 20, freq="M")
    returns = pd.DataFrame(rng.standard_normal((WINDOW + 20, 5)) * 0.04, index=months, columns=list("ABCDE"))
    rf = pd.Series(0.002, index=months)
    returns.loc[months[WINDOW + 3] :, "C"] = np.nan

    t = months[WINDOW]
    admitted = backtest.admissible(returns, rf, t)
    assert "C" in admitted, "C is present in its window and at t, so C is admissible at t"

    survivor_view = returns.loc[t:].notna().all(axis=0)
    assert not bool(survivor_view["C"]), "C is absent later, so the two rules genuinely differ here"

    rows = backtest.run_backtest(returns, rf)["per_date"]
    at_t = rows[rows["date"] == str(t)]
    assert (at_t["p_t"] == 5).all(), "admission must use only the window and month t"
    later = rows[rows["date"] == str(months[WINDOW + 5])]
    assert (later["p_t"] == 4).all()


DERIVED = pathlib.Path(__file__).resolve().parents[1] / "data" / "derived"

# off-platform reproduction tolerance, set by the solver: at tol_gap_abs 1e-13, CLARABEL's solutions
# differ by up to 5.4e-12 across BLAS builds; a monthly return is ~1e-2
SOLVER_REPRO_ATOL = 1e-9


def _stored_platform():
    return json.loads((DERIVED / "backtest.sidecar.json").read_text()).get("platform", {})


def _same_platform():
    got, want = backtest.generating_platform(), _stored_platform()
    return all(got.get(k) == want.get(k) for k in ("system", "machine"))


def _assert_identical_bytes(produced: bytes, stored_path: pathlib.Path) -> None:
    """T7.8's byte-identity gate: raise unless `produced` equals the stored file byte for byte.
    """
    expected = stored_path.read_bytes()
    if produced == expected:
        return
    n = min(len(produced), len(expected))
    at = next((i for i in range(n) if produced[i] != expected[i]), n)
    raise AssertionError(
        f"{stored_path.name}: produced bytes differ from the stored file at offset {at} "
        f"(lengths {len(produced)} and {len(expected)})"
    )


@pytest.fixture(scope="module")
def rerun():
    industries = french.load_49_industries()
    rf = french.load_rf()
    panel = industries.loc[french.coverage(industries)["first_full_month"] :]
    results = {v: backtest.run_backtest(panel, rf, variant=v) for v in backtest.VARIANTS}
    return {
        "per_date": pd.concat([r["per_date"] for r in results.values()], ignore_index=True),
        "per_asset": pd.concat([r["per_asset"] for r in results.values()], ignore_index=True),
    }


@needs_vintage
def test_the_stored_tables_reproduce_from_the_archived_vintage(rerun):
    """T7.8 against the stored files, and the cross-platform limit of "byte for byte".

    Byte-identity holds only on the platform that wrote the files: the stored bytes came from
    darwin/arm64 and CI runs linux/x86_64. Two separate mechanisms:

    - the `equal_weight` row has w = 1/49 and no solver, and its first return differs by 7e-18 on
      2.2e-02, which is one bit;
    - the QP rows differ by up to 5.4e-12 absolute, about 1e8 ulps: CLARABEL converging to a
      slightly different point at `tol_gap_abs = 1e-13` across BLAS builds.

    So the portable tolerance is set by the solver's accuracy. The window SHA-256s are identical
    either way, so the inputs agree exactly. atol=1e-9 sits three orders above the observed
    deviation and seven below a monthly return.
    """
    stored = backtest.read_csv(DERIVED / "backtest_per_date.csv")
    got = rerun["per_date"].sort_values(list(backtest.KEY), kind="mergesort").reset_index(drop=True)
    stored = stored.sort_values(list(backtest.KEY), kind="mergesort").reset_index(drop=True)

    # identical regardless of platform: the inputs, and every non-float column
    assert list(got.columns) == list(stored.columns)
    assert len(got) == len(stored)
    assert (got["window_sha256"].to_numpy() == stored["window_sha256"].to_numpy()).all()
    for col in ("universe", "variant", "estimator", "constraint", "date", "p_t"):
        assert (got[col].to_numpy() == stored[col].to_numpy()).all(), col

    # every column's worst deviation before failing, so one CI run diagnoses them all
    numeric = [c for c in got.columns if got[c].dtype.kind == "f"]
    worst = {}
    for col in numeric:
        a, b = got[col].to_numpy(), stored[col].to_numpy()
        finite = np.isfinite(a) & np.isfinite(b)
        assert (np.isfinite(a) == np.isfinite(b)).all(), f"{col}: nan pattern differs"
        if finite.any():
            worst[col] = float(np.abs(a[finite] - b[finite]).max())
    over = {c: v for c, v in worst.items() if v > SOLVER_REPRO_ATOL}
    assert not over, (
        f"columns exceeding atol={SOLVER_REPRO_ATOL:.0e}: {over}\n"
        f"all deviations: {dict(sorted(worst.items(), key=lambda kv: -kv[1]))}"
    )

    if not _same_platform():
        pytest.skip(
            f"written on {_stored_platform()}, running on {backtest.generating_platform()}; "
            "the numeric reproduction above is the portable half of T7.8"
        )

    _assert_identical_bytes(backtest.to_csv_bytes(rerun["per_date"]), DERIVED / "backtest_per_date.csv")
    produced_gz = gzip.compress(
        backtest.to_csv_bytes(rerun["per_asset"], sort_on=(*backtest.KEY, "asset")), mtime=0
    )
    _assert_identical_bytes(produced_gz, DERIVED / "backtest_per_asset.csv.gz")
    table = backtest.metrics(rerun["per_date"])
    sort_on = ("universe", "variant", "estimator", "constraint")
    _assert_identical_bytes(backtest.to_csv_bytes(table, sort_on), DERIVED / "backtest_metrics.csv")


def test_a_corrupted_stored_table_is_detected(tmp_path):
    good = (DERIVED / "backtest_metrics.csv").read_bytes()
    corrupted = good.replace(b"1.2", b"9.2", 1)
    assert corrupted != good, "the fixture must actually differ for this test to mean anything"
    copy = tmp_path / "backtest_metrics.csv"
    copy.write_bytes(corrupted)
    _assert_identical_bytes(good, DERIVED / "backtest_metrics.csv")
    with pytest.raises(AssertionError, match="differ from the stored file"):
        _assert_identical_bytes(good, copy)
    with pytest.raises(AssertionError, match="differ from the stored file"):
        _assert_identical_bytes(corrupted, DERIVED / "backtest_metrics.csv")
