"""Mechanism tests, one per gate of TARGETS.md section 10, with report/algebra.md section 3.

M4 runs on synthetic fixtures and M6 on the stored files alone, which is what CI runs; M2, M3 on
the rebuilt D and M7 need the archives and say so. The by-name tests recompute every column without
run_mechanism, so a defect shared by the script and M6 cannot pass both.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from covest import backtest, estimators, implied, mechanism, optimize
from covest.backtest import read_csv
from covest.data import french
from covest.optimize import KKT_TOL

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
_spec = importlib.util.spec_from_file_location("run_mechanism", ROOT / "experiments" / "run_mechanism.py")
run_mechanism = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_mechanism)

needs_vintage = pytest.mark.skipif(not french.vintage_present(), reason=french.HOW_TO_OBTAIN)

ROW_KEY = ["universe", "variant", "estimator", "constraint", "date", "target"]
COLUMNS = {
    "per_date": [
        *ROW_KEY, "n_active", "rho_constraint_sum", "rho_level", "rho_shape", "rho_held",
        "concordance", "n_effective", "n_active_negative_row_sum", "share_v", "aim",
    ],
    "by_asset": [
        "universe", "variant", "estimator", "constraint", "target", "asset", "months_active",
        "mean_contribution", "median_row_sum", "median_lambda_active", "months_negative_row_sum",
    ],
    "summary": [
        "variant", "estimator", "target", "n_months", "rho_constraint_sum_mean", "rho_level_mean",
        "rho_shape_mean", "rho_level_median", "rho_level_q1", "rho_level_q3", "rho_shape_median",
        "rho_shape_q1", "rho_shape_q3", "concordance_median", "concordance_q1", "concordance_q3",
        "n_effective_median", "months_negative_active_row_sum", "rho_held_max_abs", "level_share",
        "share_v_median", "share_v_q1", "share_v_q3", "aim_median", "aim_q1", "aim_q3",
    ],
}
KEYS = {
    "per_date": ROW_KEY,
    "by_asset": ["universe", "variant", "estimator", "constraint", "target", "asset"],
    "summary": ["variant", "estimator", "target"],
}


# One synthetic rebalance with binding constraints, in report/algebra.md section 3's names
def rebalance(estimator="sample", which="identity", p=30, n=60, seed=7):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((p, p))
    X = rng.multivariate_normal(np.zeros(p), A @ A.T / p + np.eye(p) * 0.15, size=n)
    X = X - X.mean(axis=0)
    S = estimators.sample_cov(X)
    Sigma_hat = S if estimator == "sample" else getattr(estimators, estimator)(X)[0]
    sol = optimize.gmv_long_only(Sigma_hat)
    lam, w = sol["lam"], sol["w"]
    # else every test of the move is vacuous
    assert (lam > KKT_TOL).sum() >= 2, f"{estimator}: fewer than two binding constraints"
    T = np.eye(p) * np.trace(S) / p if which == "identity" else estimators.const_corr_target(X)[0]
    tilde = implied.implied_covariance(Sigma_hat, lam, implied.active_set(w), w, sol["delta"])
    return {
        "X": X, "S": S, "T": T, "D": T - S, "Sigma_hat": Sigma_hat, "tilde": tilde, "lam": lam,
        "w": w, "g": mechanism.row_sums(S, T), "d2": implied.norm_sq(T - S), "p": p,
    }


# Orthogonal split of M into its projection onto 11' and the rest
def parts(M):
    uniform = np.full(M.shape, M.mean())
    return uniform, M - uniform


# ------------------------------------------------------------ M4 the algebra, synthetic


@pytest.mark.parametrize("estimator", ["sample", "lw_identity"])
@pytest.mark.parametrize("which", ["identity", "const_corr"])
def test_the_contributions_add_up_to_rho_constraint_by_projection_and_by_closed_form(estimator, which):
    d = rebalance(estimator, which)
    total = mechanism.rho_constraint_sum(d["lam"], d["g"], d["d2"])
    r = implied.implied_intensities(d["tilde"], d["Sigma_hat"], d["S"], d["T"])
    assert total == pytest.approx(r["rho_constraint"], rel=1e-12)
    assert total == pytest.approx(implied.rho_constraint_closed_form(d["S"], d["T"], d["lam"]), rel=1e-12)


@pytest.mark.parametrize("estimator", ["sample", "lw_identity"])
@pytest.mark.parametrize("which", ["identity", "const_corr"])
def test_rho_level_and_rho_shape_are_the_projections_of_the_uniform_part_and_the_remainder(estimator, which):
    d = rebalance(estimator, which)
    lam, p, D, d2 = d["lam"], d["p"], d["D"], d["d2"]
    ones = np.ones(p)
    uniform = -2 * lam.mean() * np.outer(ones, ones)
    centred = lam - lam.mean()
    remainder = -(np.outer(centred, ones) + np.outer(ones, centred))
    move = d["tilde"] - d["Sigma_hat"]
    np.testing.assert_allclose(uniform + remainder, move, rtol=0, atol=1e-14 * np.abs(d["Sigma_hat"]).max())
    assert implied.inner(uniform, remainder) == pytest.approx(0.0, abs=1e-14 * implied.norm_sq(move))

    level = mechanism.rho_level(lam, d["g"], d2)
    shape = mechanism.rho_shape(lam, d["g"], d2)
    assert level == pytest.approx(implied.inner(uniform, D) / d2, abs=1e-12)
    assert shape == pytest.approx(implied.inner(remainder, D) / d2, abs=1e-12)
    # both parts non-trivial, else vacuous
    assert min(abs(level), abs(shape)) > 1e-6


def test_rho_shape_is_twice_the_covariance_of_multipliers_and_row_sums_divisor_p_over_d2():
    # the demeaned form src avoids (T7.3)
    for which in ("identity", "const_corr"):
        d = rebalance(which=which)
        lam, g = d["lam"], d["g"]
        explicit = 2 * np.sum((lam - lam.mean()) * (g - g.mean())) / (d["p"] * d["d2"])
        assert mechanism.rho_shape(lam, g, d["d2"]) == pytest.approx(explicit, abs=1e-12)


@pytest.mark.parametrize("c", [0.01, -0.05, 0.3])
def test_adding_c_times_11t_to_sigma_tilde_moves_rho_level_and_leaves_rho_shape_fixed(c):
    d = rebalance()
    p, D, d2, lam = d["p"], d["D"], d["d2"], d["lam"]
    ones = np.ones(p)
    moved = d["tilde"] + c * np.outer(ones, ones)

    level_0, shape_0 = (implied.inner(m, D) / d2 for m in parts(d["tilde"] - d["Sigma_hat"]))
    level_c, shape_c = (implied.inner(m, D) / d2 for m in parts(moved - d["Sigma_hat"]))
    assert shape_c == pytest.approx(shape_0, abs=1e-12)
    assert abs(level_c - level_0) > 1e-6
    assert level_c - level_0 == pytest.approx(-c * d["g"].mean() / d2, abs=1e-12)

    # through lambda: S_tilde + c 11' is lambda - c/2
    shifted = lam - c / 2
    np.testing.assert_allclose(
        moved, d["Sigma_hat"] - (np.outer(shifted, ones) + np.outer(ones, shifted)), rtol=0, atol=1e-15
    )
    assert mechanism.rho_level(shifted, d["g"], d2) == pytest.approx(level_c, abs=1e-12)
    assert mechanism.rho_shape(shifted, d["g"], d2) == pytest.approx(shape_0, abs=1e-12)
    assert mechanism.rho_shape(lam, d["g"], d2) == pytest.approx(shape_0, abs=1e-12)


def random_symmetric(p, seed):
    A = np.random.default_rng(seed).standard_normal((p, p))
    return (A + A.T) / 2


@pytest.mark.parametrize("which", ["identity", "const_corr", "random"])
def test_share_v_equals_a_least_squares_projection_onto_its_p_basis_matrices(which):
    D = random_symmetric(17, 5) if which == "random" else rebalance(which=which)["D"]
    p = D.shape[0]
    ones = np.ones(p)
    basis = np.column_stack([(np.outer(e, ones) + np.outer(ones, e)).ravel() for e in np.eye(p)])
    coef, *_ = np.linalg.lstsq(basis, D.ravel(), rcond=None)
    fitted = (basis @ coef).reshape(p, p)

    g = -D.sum(axis=1)  # D1 = -g
    d2 = implied.norm_sq(D)
    assert mechanism.share_v(g, d2) == pytest.approx(implied.norm_sq(fitted) / d2, rel=1e-12)
    np.testing.assert_allclose(mechanism.projection_v(D), fitted, rtol=0, atol=1e-12 * np.abs(D).max())
    assert np.abs((D - mechanism.projection_v(D)).sum(axis=1)).max() <= 1e-12 * np.abs(g).max()


def test_share_v_is_one_for_a_matrix_in_v_and_one_over_p_for_the_identity():
    a = np.random.default_rng(3).standard_normal(12)
    ones = np.ones(12)
    in_v = np.outer(a, ones) + np.outer(ones, a)
    assert mechanism.share_v(-in_v.sum(axis=1), implied.norm_sq(in_v)) == pytest.approx(1.0, abs=1e-12)
    for p in (3, 12, 49):
        eye = np.eye(p)
        assert mechanism.share_v(-eye.sum(axis=1), implied.norm_sq(eye)) == pytest.approx(1 / p, rel=1e-12)


@pytest.mark.parametrize("which", ["identity", "const_corr"])
def test_no_multiplier_vector_gives_cos_squared_above_share_v(which):
    d = rebalance(which=which)
    p, D, d2, g = d["p"], d["D"], d["d2"], d["g"]
    share = mechanism.share_v(g, d2)
    ones = np.ones(p)
    rng = np.random.default_rng(11)
    draws = [
        # sparse, as binding
        *(rng.exponential(size=p) * (rng.random(p) < 0.3) for _ in range(300)),
        *(rng.exponential(size=p) for _ in range(300)),
        *(rng.standard_normal(p) for _ in range(300)),
    ]
    for lam in draws:
        move = -(np.outer(lam, ones) + np.outer(ones, lam))
        if implied.norm_sq(move) == 0.0:
            continue
        cos = implied.inner(move, D) / np.sqrt(implied.norm_sq(move) * d2)
        assert cos**2 <= share * (1 + 1e-12)
        assert cos == pytest.approx(mechanism.aim(lam, g, d2) * np.sqrt(share), abs=1e-12)
    best = (g - g.sum() / (2 * p)) / p
    assert mechanism.aim(best, g, d2) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("which", ["identity", "const_corr"])
def test_on_the_sample_row_aim_times_root_share_v_is_cos_theta(which):
    d = rebalance("sample", which)
    r = implied.implied_intensities(d["tilde"], d["S"], d["S"], d["T"])
    product = mechanism.aim(d["lam"], d["g"], d["d2"]) * np.sqrt(mechanism.share_v(d["g"], d["d2"]))
    assert product == pytest.approx(r["cos_theta"], abs=1e-12)


def test_the_row_sums_take_the_two_forms_of_algebra_section_3():
    d = rebalance()
    S, X, p = d["S"], d["X"], d["p"]
    m = np.trace(S) / p
    # identity: p cov(r_i, r_ew) - m
    got = mechanism.row_sums(S, np.eye(p) * m)
    np.testing.assert_allclose(got, p * (S @ np.full(p, 1 / p)) - m, rtol=0, atol=1e-14 * np.abs(S).sum())
    # constant correlation: volatility-weighted excess correlations
    F, r_bar = estimators.const_corr_target(X)
    sd = np.sqrt(np.diag(S))
    weighted = np.outer(sd, sd) * (S / np.outer(sd, sd) - r_bar)
    np.fill_diagonal(weighted, 0.0)
    np.testing.assert_allclose(mechanism.row_sums(S, F), weighted.sum(axis=1), rtol=0,
                               atol=1e-14 * np.abs(S).sum())


def test_concordance_n_effective_and_rho_held_on_hand_fixtures():
    active = np.array([True, True, True, False])
    one_sign = np.array([0.1, 0.2, 0.1, -5.0])
    assert mechanism.concordance(one_sign, active) == 1.0  # the held asset is not counted
    assert mechanism.rho_held(one_sign, active) == -5.0
    assert mechanism.concordance(np.array([0.1, -0.1, 0.0, 3.0]), active) == 0.0
    assert mechanism.n_effective(np.array([0.2, 0.2, 0.2, 9.0]), active) == pytest.approx(3.0, rel=1e-15)
    assert mechanism.n_effective(np.array([0.4, 0.0, 0.0, 9.0]), active) == 1.0
    assert np.isnan(mechanism.concordance(np.array([0.0, 0.0, 0.0, 1.0]), active))
    assert np.isnan(mechanism.n_effective(np.array([0.0, 0.0, 0.0, 1.0]), active))
    assert np.isnan(mechanism.concordance(np.ones(3), np.zeros(3, dtype=bool)))


# ------------------------------------------------- M6 on the stored files, no archives


@pytest.fixture(scope="module")
def inputs():
    return {
        "row_sums": read_csv(DERIVED / "mechanism_row_sums.csv.gz"),
        "per_asset": read_csv(DERIVED / "backtest_per_asset.csv.gz"),
        "extension": read_csv(DERIVED / "extension_per_date.csv"),
    }


@pytest.fixture(scope="module")
def stored():
    return {name: read_csv(DERIVED / run_mechanism.FILES[name]) for name in COLUMNS}


@pytest.fixture(scope="module")
def recomputed(inputs):
    return run_mechanism.tables(**inputs)


# Same rows and columns; floats to rtol relative with the same nan pattern, the rest exactly
def assert_agree(got, want, key, rtol=1e-12):
    assert list(got.columns) == list(want.columns)
    got = got.sort_values(key, kind="mergesort").reset_index(drop=True)
    want = want.sort_values(key, kind="mergesort").reset_index(drop=True)
    assert len(got) == len(want)
    for column in want.columns:
        a, b = got[column].to_numpy(), want[column].to_numpy()
        if want[column].dtype.kind == "f":
            a = a.astype(float)
            assert (np.isnan(a) == np.isnan(b)).all(), column
            kept = ~np.isnan(b)
            assert (np.abs(a[kept] - b[kept]) <= rtol * np.abs(b[kept])).all(), column
        else:
            assert (a == b).all(), column


@pytest.mark.parametrize("name", ["per_date", "by_asset", "summary"])
def test_every_column_of_the_stored_table_is_recomputed_from_stored_files_alone(
    name, stored, recomputed
):
    assert list(stored[name].columns) == COLUMNS[name]
    assert_agree(recomputed[name][COLUMNS[name]], stored[name], KEYS[name])


def test_the_recomputation_check_catches_one_changed_value(stored, recomputed):
    corrupted = stored["per_date"].copy()
    corrupted.loc[17, "rho_shape"] *= 1 + 1e-11
    with pytest.raises(AssertionError, match="rho_shape"):
        assert_agree(recomputed["per_date"][COLUMNS["per_date"]], corrupted, KEYS["per_date"])


def test_the_stored_tables_cover_the_extension_grid_and_nothing_else(inputs, stored):
    extension = inputs["extension"].sort_values(ROW_KEY, kind="mergesort").reset_index(drop=True)
    per_date = stored["per_date"].sort_values(ROW_KEY, kind="mergesort").reset_index(drop=True)
    assert len(per_date) == 565 * 2 * 4 * 2  # months x variants x matrices x targets
    assert (per_date[ROW_KEY].to_numpy() == extension[ROW_KEY].to_numpy()).all()
    assert (per_date["n_active"].to_numpy() == extension["n_active"].to_numpy()).all()
    assert len(inputs["row_sums"]) == 565 * 2 * 2 * 49
    assert len(stored["by_asset"]) == 2 * 4 * 2 * 49
    assert len(stored["summary"]) == 2 * 4 * 2


def test_aim_is_on_the_sample_rows_only_and_share_v_belongs_to_the_window_and_target(stored):
    per_date = stored["per_date"]
    sample = per_date["estimator"] == "sample"
    assert per_date.loc[sample, "aim"].notna().all()
    assert per_date.loc[~sample, "aim"].isna().all()
    assert (per_date.groupby(["variant", "date", "target"])["share_v"].nunique() == 1).all()


def test_the_stored_coefficients_add_up_to_the_stored_rho_constraint(inputs, stored, recomputed):
    # M1; the recomputed sum |c_i| sets only the scale
    frame = stored["per_date"].merge(
        inputs["extension"][[*ROW_KEY, "rho_constraint"]], on=ROW_KEY, validate="one_to_one"
    ).merge(recomputed["per_date"][[*ROW_KEY, "abs_sum"]], on=ROW_KEY, validate="one_to_one")
    assert len(frame) == 9040
    assert run_mechanism.gate_m1(frame) <= run_mechanism.M1_TOL


def test_aim_times_root_share_v_is_the_stored_cos_theta_on_every_sample_row(inputs, stored):
    # M3: checks lam'g and ||Delta||; share_v cancels here
    frame = stored["per_date"].merge(
        inputs["extension"][[*ROW_KEY, "cos_theta"]], on=ROW_KEY, validate="one_to_one"
    )
    assert (frame["estimator"] == "sample").sum() == 565 * 2 * 2
    assert run_mechanism.gate_m3_cos(frame) <= run_mechanism.M3_COS_TOL


def test_the_stored_mean_contributions_add_up_to_the_mean_coefficient(stored):
    # M5
    by_asset = stored["by_asset"]
    assert (by_asset.groupby(KEYS["by_asset"][:-1])["asset"].nunique() == 49).all()
    assert run_mechanism.gate_m5(stored["per_date"], by_asset) <= run_mechanism.M5_TOL


# Stored multipliers, row sums and d2 joined by name: one row per row key and asset
@pytest.fixture(scope="module")
def joined(inputs):
    frame = inputs["per_asset"].merge(inputs["row_sums"], on=["universe", "variant", "date", "asset"])
    frame = frame.merge(inputs["extension"][[*ROW_KEY, "d2"]], on=ROW_KEY, validate="many_to_one")
    assert len(frame) == 9040 * 49
    frame["p"] = frame.groupby(ROW_KEY)["asset"].transform("size")
    frame["c"] = 2.0 * frame["lam"] * frame["row_sum"] / (frame["p"] * frame["d2"])
    frame["is_active"] = frame["w"] <= KKT_TOL
    return frame


# Same nan pattern; |got - want| <= rtol * scale, scale |want| unless given
def close(got, want, rtol=1e-10, scale=None):
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    assert (np.isnan(got) == np.isnan(want)).all()
    kept = ~np.isnan(want)
    scale = np.abs(want) if scale is None else np.asarray(scale, dtype=float)
    assert (np.abs(got[kept] - want[kept]) <= rtol * scale[kept]).all()


def test_every_per_date_column_follows_from_the_stored_inputs_joined_by_name(joined, stored):
    f = joined.assign(
        lam_dev=joined["lam"] - joined.groupby(ROW_KEY)["lam"].transform("mean"),
        g_dev=joined["row_sum"] - joined.groupby(ROW_KEY)["row_sum"].transform("mean"),
        c_act=joined["c"].where(joined["is_active"], 0.0),
        c_held=joined["c"].where(~joined["is_active"], 0.0),
        c_abs=joined["c"].abs(),
        negative_active=joined["is_active"] & (joined["row_sum"] < 0),
    )
    f["cross"] = f["lam_dev"] * f["g_dev"]
    f["abs_act"] = f["c_act"].abs()
    f["sq_act"] = f["c_act"] ** 2
    want = f.groupby(ROW_KEY).agg(
        n_active=("is_active", "sum"), n_active_negative_row_sum=("negative_active", "sum"),
        rho_constraint_sum=("c", "sum"), rho_held=("c_held", "sum"), abs_sum=("c_abs", "sum"),
        sum_act=("c_act", "sum"), abs_act=("abs_act", "sum"), sq_act=("sq_act", "sum"),
        cross=("cross", "sum"), lam_sum=("lam", "sum"), g_sum=("row_sum", "sum"),
        p=("p", "first"), d2=("d2", "first"),
    ).reset_index()
    want["rho_level"] = 2.0 * (want["lam_sum"] / want["p"]) * (want["g_sum"] / want["p"]) / want["d2"]
    # the demeaned form, a different route from the script's difference
    want["rho_shape"] = 2.0 * want["cross"] / (want["p"] * want["d2"])
    nonzero = want["abs_act"] > 0
    want["concordance"] = (want["sum_act"].abs() / want["abs_act"]).where(nonzero)
    want["n_effective"] = (want["abs_act"] ** 2 / want["sq_act"]).where(nonzero)
    got = stored["per_date"].merge(want, on=ROW_KEY, suffixes=("", "_w"), validate="one_to_one")
    assert len(got) == 9040
    for column in ("n_active", "n_active_negative_row_sum"):
        assert (got[column] == got[f"{column}_w"]).all(), column
    for column in ("rho_constraint_sum", "rho_held"):
        close(got[column], got[f"{column}_w"], scale=got["abs_sum"])
    for column in ("concordance", "n_effective"):
        close(got[column], got[f"{column}_w"])
    # cancellation-limited where the two parts nearly offset
    parts = got["rho_level_w"].abs() + got["rho_shape_w"].abs()
    for column in ("rho_level", "rho_shape"):
        close(got[column], got[f"{column}_w"], scale=parts)


def test_share_v_and_aim_follow_from_a_second_route_through_the_projection(joined, stored):
    # a_k = (-g_k + 1'g / (2p)) / p, so ||P_V(D)||^2 = 2a'a + 2(1'a)^2 / p
    total = joined.groupby(ROW_KEY)["row_sum"].transform("sum")
    f = joined.assign(a=(-joined["row_sum"] + total / (2 * joined["p"])) / joined["p"])
    f["a_sq"] = f["a"] ** 2
    f["lam_sq"] = f["lam"] ** 2
    f["lam_g"] = f["lam"] * f["row_sum"]
    want = f.groupby(ROW_KEY).agg(
        a_sq=("a_sq", "sum"), a_sum=("a", "sum"), lam_sq=("lam_sq", "sum"),
        lam_sum=("lam", "sum"), lam_g=("lam_g", "sum"), p=("p", "first"), d2=("d2", "first"),
    ).reset_index()
    projection = 2.0 * want["a_sq"] + 2.0 * want["a_sum"] ** 2 / want["p"]
    want["share_v"] = projection / want["d2"]
    move = np.sqrt(2.0 * want["lam_sq"] + 2.0 * want["lam_sum"] ** 2 / want["p"])
    cosine = 2.0 * want["lam_g"] / want["p"] / (move * np.sqrt(projection))
    want["aim"] = cosine.where(want["estimator"] == "sample")
    got = stored["per_date"].merge(
        want[[*ROW_KEY, "share_v", "aim"]], on=ROW_KEY, suffixes=("", "_w"), validate="one_to_one"
    )
    close(got["share_v"], got["share_v_w"], rtol=1e-12)
    close(got["aim"], got["aim_w"])
    assert ((got["share_v"] > 0) & (got["share_v"] <= 1)).all()


@pytest.fixture(scope="module")
def by_asset_wanted(joined):
    f = joined.assign(lam_active=joined["lam"].where(joined["is_active"]), negative=joined["row_sum"] < 0)
    return f.groupby(KEYS["by_asset"]).agg(
        months_active=("is_active", "sum"), mean_contribution=("c", "mean"),
        median_row_sum=("row_sum", "median"), median_lambda_active=("lam_active", "median"),
        months_negative_row_sum=("negative", "sum"),
    ).reset_index()


def assert_by_asset_matches(table, wanted):
    got = table.merge(wanted, on=KEYS["by_asset"], suffixes=("", "_w"), validate="one_to_one")
    assert len(got) == len(table) == len(wanted) == 784
    for column in ("months_active", "months_negative_row_sum"):
        assert (got[column] == got[f"{column}_w"]).all(), column
    for column in ("mean_contribution", "median_row_sum", "median_lambda_active"):
        close(got[column], got[f"{column}_w"])


def test_every_by_asset_column_follows_from_the_stored_inputs_joined_by_name(stored, by_asset_wanted):
    assert_by_asset_matches(stored["by_asset"], by_asset_wanted)


def test_the_by_name_check_catches_industry_labels_shifted_by_one(stored, by_asset_wanted):
    # totals survive the shift, so only a by-name check sees it
    shifted = stored["by_asset"].copy()
    groups = shifted.groupby(KEYS["by_asset"][:-1])["asset"]
    shifted["asset"] = groups.transform(lambda s: np.roll(s.to_numpy(), 1))
    with pytest.raises(AssertionError):
        assert_by_asset_matches(shifted, by_asset_wanted)


def test_every_summary_column_follows_its_definition_in_targets_section_10(stored):
    summary = stored["summary"].set_index(KEYS["summary"])
    for (variant, estimator, target), x in stored["per_date"].groupby(KEYS["summary"]):
        row = summary.loc[(variant, estimator, target)]
        assert row["n_months"] == len(x) == 565
        assert row["months_negative_active_row_sum"] == int((x["n_active_negative_row_sum"] > 0).sum())
        close([row["rho_held_max_abs"]], [x["rho_held"].abs().max()])
        close([row["n_effective_median"]], [x["n_effective"].median()])
        for column in ("rho_constraint_sum", "rho_level", "rho_shape"):
            close([row[f"{column}_mean"]], [x[column].mean()])
        for column in ("rho_level", "rho_shape", "concordance", "share_v", "aim"):
            got = [row[f"{column}_q1"], row[f"{column}_median"], row[f"{column}_q3"]]
            want = [x[column].quantile(0.25), x[column].median(), x[column].quantile(0.75)]
            if column in ("share_v", "aim") and estimator != "sample":
                want = [np.nan] * 3
            close(got, want)
        share = x["rho_level"].mean() / x["rho_constraint_sum"].mean()
        close([row["level_share"]], [share if target == "identity" else np.nan])


def one_month(inputs, variant="centred", date="1979-07"):
    return {
        name: frame[(frame["variant"] == variant) & (frame["date"] == date)].copy()
        for name, frame in inputs.items()
    }


def test_a_permutation_of_lambda_within_one_month_fails_m1(inputs):
    month = one_month(inputs)
    assert run_mechanism.gate_m1(run_mechanism.tables(**month)["per_date"]) <= run_mechanism.M1_TOL

    per_asset = month["per_asset"]
    rows = per_asset["estimator"] == "sample"
    lam = per_asset.loc[rows, "lam"].to_numpy()
    permuted = np.roll(lam, 1)
    assert not np.array_equal(permuted, lam)
    per_asset.loc[rows, "lam"] = permuted
    tables = run_mechanism.tables(month["row_sums"], per_asset, month["extension"])
    with pytest.raises(SystemExit, match="M1 fails at 49_industries centred sample long_only 1979-07"):
        run_mechanism.gate_m1(tables["per_date"])


def test_dropping_the_factor_two_fails_m1(inputs, monkeypatch):
    month = one_month(inputs)
    monkeypatch.setattr(mechanism, "contributions", lambda lam, g, d2: lam * g / (g.size * d2))
    with pytest.raises(SystemExit, match="M1 fails"):
        run_mechanism.gate_m1(run_mechanism.tables(**month)["per_date"])


def test_a_share_v_missing_its_squared_sum_term_fails_m3():
    d = rebalance()
    g, window = run_mechanism.window_row(d["S"], d["T"])
    p, d2 = g.size, window["d2_rebuilt"]
    row = dict(zip(ROW_KEY, ["synthetic", "centred", "sample", "long_only", "2000-01", "identity"]))
    right = pd.DataFrame([{**row, **window, "share_v": mechanism.share_v(g, d2)}])
    wrong = pd.DataFrame([{**row, **window, "share_v": 2 * np.sum(g * g) / (p * p * d2)}])
    run_mechanism.gate_m3_projection(right)
    with pytest.raises(SystemExit, match="M3 fails"):
        run_mechanism.gate_m3_projection(wrong)


# --------------------------------------------------------- M2 and M7, with the archives


@pytest.fixture(scope="module")
def rerun(tmp_path_factory):
    out = tmp_path_factory.mktemp("mechanism")
    return out, run_mechanism.main(out)


# Bytes repeat only where they were written (T7.8); the inputs' sidecar records where
def _same_platform():
    want = json.loads((DERIVED / "backtest.sidecar.json").read_text()).get("platform", {})
    got = backtest.generating_platform()
    return all(got.get(k) == want.get(k) for k in ("system", "machine")), want


@needs_vintage
def test_every_rebuilt_window_and_its_squared_norm_match_the_stored_ones(rerun):
    # M2
    _, result = rerun
    rows = read_csv(DERIVED / "extension_per_date.csv").merge(
        result["windows"], on=["universe", "variant", "date", "target"], suffixes=("", "_rebuilt"),
        validate="many_to_one",
    )
    assert len(rows) == 9040
    assert (rows["window_sha256_rebuilt"] == rows["window_sha256"]).all()
    assert (np.abs(rows["d2_rebuilt"] - rows["d2"]) <= 1e-14 * np.abs(rows["d2"])).all()


@needs_vintage
def test_the_rebuilt_projection_leaves_no_row_sum_and_matches_the_stored_share_v(rerun, stored):
    # M3 on the rebuilt D
    _, result = rerun
    windows = result["windows"]
    assert (windows["row_sum_residual"] <= 1e-12 * windows["max_abs_g"]).all()
    rows = stored["per_date"].merge(windows, on=["universe", "variant", "date", "target"],
                                       validate="many_to_one")
    assert (np.abs(rows["share_v"] - rows["share_explicit"]) <= 1e-12 * rows["share_explicit"]).all()


@needs_vintage
def test_a_rerun_writes_all_four_stored_files_byte_for_byte(rerun):
    # M7 (T7.8)
    out, _ = rerun
    same, stored_on = _same_platform()
    if not same:
        pytest.skip(f"written on {stored_on}, running on {backtest.generating_platform()}")
    for name in run_mechanism.FILES.values():
        assert (out / name).read_bytes() == (DERIVED / name).read_bytes(), name
