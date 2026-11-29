"""Tests of TARGETS.md section 10.1, U1 to U6, with report/algebra.md section 3
("The uniform share of the line itself").

U5 runs on synthetic fixtures and the rest on the stored files alone, so CI runs all of it. The
U6 recomputation joins the stored inputs by key without run_mechanism_own or covest.mechanism,
so a defect shared by the script and a test cannot pass both.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from covest import estimators, implied, mechanism
from covest.backtest import read_csv

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"
_spec = importlib.util.spec_from_file_location("run_mechanism_own", ROOT / "experiments" / "run_mechanism_own.py")
run_mechanism_own = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_mechanism_own)

ROW_KEY = ["universe", "variant", "estimator", "constraint", "date", "target"]
WINDOW_KEY = ["universe", "variant", "date", "target"]
BACKTEST_KEY = ["universe", "variant", "estimator", "constraint", "date"]
SUMMARY_KEY = ["variant", "estimator", "target"]
SCOPE = ["lw_identity", "oas"]
FILES = {"per_date": "mechanism_own_per_date.csv", "summary": "mechanism_own_summary.csv"}
KEYS = {"per_date": ROW_KEY, "summary": SUMMARY_KEY}
COLUMNS = {
    "per_date": [
        *ROW_KEY, "uniform_share_target", "rho_input", "rho_input_level", "rho_input_shape",
        "rho_constraint", "rho_level", "rho_shape", "ratio_whole", "ratio_shape",
    ],
    "summary": [
        *SUMMARY_KEY, "n_months", "uniform_share_target_median", "uniform_share_target_q1",
        "uniform_share_target_q3", "uniform_share_target_min", "uniform_share_target_max",
        "own_level_share", "rho_input_shape_median", "rho_input_shape_q1", "rho_input_shape_q3",
        "ratio_whole_median", "ratio_whole_q1", "ratio_whole_q3", "ratio_shape_median",
        "ratio_shape_q1", "ratio_shape_q3", "ratio_of_medians_whole", "ratio_of_medians_shape",
        "months_ratio_shape_above_one", "months_ratio_shape_below_whole",
    ],
}

# TARGETS.md section 10.1
U4_TOL = 1e-9
U6_TOL = 1e-12


# Same nan pattern; |got - want| <= rtol |want|
def close(got, want, rtol=U6_TOL):
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    assert (np.isnan(got) == np.isnan(want)).all()
    kept = ~np.isnan(want)
    assert (np.abs(got[kept] - want[kept]) <= rtol * np.abs(want[kept])).all()


# Same rows and columns; floats to rtol relative with the same nan pattern, the rest exactly
def assert_agree(got, want, key, rtol=U6_TOL):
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


# ------------------------------------------------------------ U5 the algebra, synthetic


def window(p=30, n=60, seed=7):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((p, p))
    X = rng.multivariate_normal(np.zeros(p), A @ A.T / p + np.eye(p) * 0.15, size=n)
    X = X - X.mean(axis=0)
    return X, estimators.sample_cov(X)


# <M, 11'> / ||11'||^2 times 11', assembled as a matrix
def along_ones(M):
    J = np.ones(M.shape)
    return implied.inner(M, J) / implied.norm_sq(J) * J


# D = T - S on a synthetic window, or a random symmetric D
def line(which):
    X, S = window()
    p = S.shape[0]
    if which == "random":
        A = np.random.default_rng(5).standard_normal((p, p))
        return (A + A.T) / 2
    T = np.eye(p) * np.trace(S) / p if which == "identity" else estimators.const_corr_target(X)[0]
    return T - S


@pytest.mark.parametrize("which", ["identity", "const_corr", "random"])
def test_u5_u_is_the_share_of_d_along_11t_by_explicit_projection(which):
    D = line(which)
    g, d2 = -D.sum(axis=1), implied.norm_sq(D)  # D1 = -g
    u = mechanism.uniform_share(g, d2)
    assert u == pytest.approx(implied.norm_sq(along_ones(D)) / d2, rel=1e-12)
    # 11' lies in V
    assert u <= mechanism.share_v(g, d2)


def test_u5_u_is_one_along_11t_and_one_over_p_for_the_identity():
    for p in (3, 12, 49):
        for c in (0.7, -2.3):
            D = np.full((p, p), c)
            assert mechanism.uniform_share(-D.sum(axis=1), implied.norm_sq(D)) == pytest.approx(1.0, rel=1e-12)
        eye = np.eye(p)
        assert mechanism.uniform_share(-eye.sum(axis=1), implied.norm_sq(eye)) == pytest.approx(1 / p, rel=1e-12)


@pytest.mark.parametrize("estimator", ["lw_identity", "oas", "fixed"])
def test_u5_the_estimators_own_move_splits_as_rho_u_and_rho_one_minus_u(estimator):
    X, S = window()
    D = line("identity")
    if estimator == "fixed":
        rho = 0.3
        Sigma_hat = S + rho * D
    else:
        Sigma_hat, rho = getattr(estimators, estimator)(X)
    move = Sigma_hat - S
    np.testing.assert_allclose(move, rho * D, rtol=0, atol=1e-14 * np.abs(S).max())
    d2 = implied.norm_sq(D)
    u = mechanism.uniform_share(-D.sum(axis=1), d2)
    uniform = along_ones(move)
    level = implied.inner(uniform, D) / d2
    shape = implied.inner(move - uniform, D) / d2
    assert level == pytest.approx(rho * u, abs=1e-12)
    assert shape == pytest.approx(rho * (1 - u), abs=1e-12)
    # both parts non-trivial, else vacuous
    assert min(abs(level), abs(shape)) > 1e-6


# Fully invested minimum-variance weights, no other constraint
def gmv(M):
    w = np.linalg.solve(M, np.ones(M.shape[0]))
    return w / np.sum(w)


@pytest.mark.parametrize("estimator", ["lw_identity", "oas"])
def test_u5_removing_the_uniform_part_of_the_own_move_leaves_the_minimum_variance_weights(estimator):
    X, S = window()
    Sigma_hat, _ = getattr(estimators, estimator)(X)
    uniform = along_ones(Sigma_hat - S)
    np.testing.assert_allclose(gmv(Sigma_hat - uniform), gmv(Sigma_hat), rtol=0, atol=1e-10)
    assert np.abs(gmv(S + uniform) - gmv(Sigma_hat)).max() > 1e-4


# ---------------------------------------------- U1 to U4 on the stored files, no archives


@pytest.fixture(scope="module")
def inputs():
    return {
        "row_sums": read_csv(DERIVED / "mechanism_row_sums.csv.gz"),
        "mechanism_per_date": read_csv(DERIVED / "mechanism_per_date.csv"),
        "extension": read_csv(DERIVED / "extension_per_date.csv"),
    }


@pytest.fixture(scope="module")
def stored():
    return {name: read_csv(DERIVED / file) for name, file in FILES.items()}


def test_the_stored_tables_cover_the_scope_in_key_order(stored):
    per_date, summary = stored["per_date"], stored["summary"]
    assert len(per_date) == 565 * 2 * 2  # months x variants x matrices
    assert len(summary) == 4
    assert set(per_date["estimator"]) == set(SCOPE) and set(per_date["target"]) == {"identity"}
    for name, frame in stored.items():
        assert list(frame.columns) == COLUMNS[name]
        ordered = frame.sort_values(KEYS[name], kind="mergesort")
        assert (ordered[KEYS[name]].to_numpy() == frame[KEYS[name]].to_numpy()).all(), name
    # u belongs to the window and the target
    assert (per_date.groupby(["variant", "date"])["uniform_share_target"].nunique() == 1).all()


def test_u1_d2_is_one_value_per_window_and_target_across_the_four_matrices(inputs):
    extension = inputs["extension"]
    groups = extension.groupby(WINDOW_KEY)
    assert (groups["estimator"].nunique() == 4).all()
    assert (groups["d2"].nunique() == 1).all()
    assert run_mechanism_own.gate_u1(extension) == 0.0


def test_u1_fails_on_one_d2_moved_by_one_ulp(inputs):
    extension = inputs["extension"].copy()
    i = extension.index[(extension["target"] == "identity") & (extension["estimator"] == "oas")][3]
    extension.loc[i, "d2"] = np.nextafter(extension.loc[i, "d2"], np.inf)
    with pytest.raises(SystemExit, match="U1 fails"):
        run_mechanism_own.gate_u1(extension)


def test_u2_each_estimators_own_move_lies_on_the_identity_line(inputs, stored):
    rows = stored["per_date"][ROW_KEY].merge(inputs["extension"], on=ROW_KEY, validate="one_to_one")
    assert len(rows) == 2260
    assert (rows["residual_input"] <= 1e-20).all()
    explicit = rows["explicit_intensity"]
    assert (np.abs(rows["rho_input"] - explicit) <= 1e-12 * np.abs(explicit)).all()
    run_mechanism_own.gate_u2(rows)


def test_u3_the_stored_u_is_positive_and_within_share_v(inputs, stored):
    rows = stored["per_date"].merge(
        inputs["mechanism_per_date"][[*ROW_KEY, "share_v"]], on=ROW_KEY, validate="one_to_one"
    )
    assert len(rows) == 2260
    u = rows["uniform_share_target"]
    assert (u > 0).all()
    assert (u - rows["share_v"] <= 1e-12 * rows["share_v"]).all()
    run_mechanism_own.gate_u3(rows)


# u = rho_level^2 d2 / (4 lam_bar^2 p) on every matrix against the identity, no row sum read
@pytest.fixture(scope="module")
def second_route(inputs):
    per_asset = read_csv(DERIVED / "backtest_per_asset.csv.gz")
    # held assets' residue included, as in rho_level
    lam = per_asset.groupby(BACKTEST_KEY).agg(lam_bar=("lam", "mean"), p=("asset", "size")).reset_index()
    mech = inputs["mechanism_per_date"]
    rows = mech[mech["target"] == "identity"][[*ROW_KEY, "rho_level"]]
    rows = rows.merge(inputs["extension"][[*ROW_KEY, "d2"]], on=ROW_KEY, validate="one_to_one")
    rows = rows.merge(lam, on=BACKTEST_KEY, validate="many_to_one")
    assert len(rows) == 565 * 2 * 4
    rows["u_route"] = rows["rho_level"] ** 2 * rows["d2"] / (4.0 * rows["lam_bar"] ** 2 * rows["p"])
    return rows


# |u - second route| / u, each row's u against all four matrices of its window
def u4_misses(per_date, route):
    pairs = per_date[[*WINDOW_KEY, "uniform_share_target"]].merge(
        route[[*WINDOW_KEY, "u_route"]], on=WINDOW_KEY, validate="many_to_many"
    )
    assert len(pairs) == 4 * len(per_date)
    u = pairs["uniform_share_target"].to_numpy()
    return np.abs(u - pairs["u_route"].to_numpy()) / u


def test_u4_u_agrees_with_a_second_route_through_rho_level_and_the_multipliers(stored, second_route):
    assert u4_misses(stored["per_date"], second_route).max() <= U4_TOL


def test_ratio_of_medians_whole_is_the_extension_summarys_ratio(stored):
    extension = read_csv(DERIVED / "extension_summary.csv")
    rows = stored["summary"].merge(extension, on=SUMMARY_KEY, validate="one_to_one")
    assert len(rows) == 4
    close(rows["ratio_of_medians_whole"], rows["rho_constraint_median"] / rows["rho_input_median"])


# ----------------------------------------- U6 by key, without run_mechanism_own or covest.mechanism


@pytest.fixture(scope="module")
def wanted(inputs):
    extension = inputs["extension"]
    rows = extension[(extension["target"] == "identity") & extension["estimator"].isin(SCOPE)]
    windows = inputs["row_sums"].groupby(WINDOW_KEY).agg(g_sum=("row_sum", "sum"), p=("asset", "size"))
    f = rows[[*ROW_KEY, "rho_input", "rho_constraint", "d2"]].merge(
        windows.reset_index(), on=WINDOW_KEY, validate="many_to_one"
    ).merge(inputs["mechanism_per_date"][[*ROW_KEY, "rho_level", "rho_shape"]], on=ROW_KEY,
            validate="one_to_one")
    assert len(f) == 2260
    # g_bar^2 / (p ||D||^2), the other form in report/algebra.md section 3
    f["uniform_share_target"] = (f["g_sum"] / f["p"]) ** 2 / (f["p"] * f["d2"])
    f["rho_input_level"] = f["rho_input"] * f["uniform_share_target"]
    f["rho_input_shape"] = f["rho_input"] - f["rho_input_level"]
    f["ratio_whole"] = f["rho_constraint"] / f["rho_input"]
    f["ratio_shape"] = f["rho_shape"] / f["rho_input_shape"]
    per_date = f[COLUMNS["per_date"]]

    summary = []
    for (variant, estimator, target), x in per_date.groupby(SUMMARY_KEY):
        u = x["uniform_share_target"]
        row = {
            "variant": variant, "estimator": estimator, "target": target, "n_months": len(x),
            "uniform_share_target_median": u.median(), "uniform_share_target_q1": u.quantile(0.25),
            "uniform_share_target_q3": u.quantile(0.75), "uniform_share_target_min": u.min(),
            "uniform_share_target_max": u.max(),
            "own_level_share": x["rho_input_level"].mean() / x["rho_input"].mean(),
            "ratio_of_medians_whole": x["rho_constraint"].median() / x["rho_input"].median(),
            "ratio_of_medians_shape": x["rho_shape"].median() / x["rho_input_shape"].median(),
            "months_ratio_shape_above_one": int((x["ratio_shape"] > 1.0).sum()),
            "months_ratio_shape_below_whole": int((x["ratio_shape"] < x["ratio_whole"]).sum()),
        }
        for column in ("rho_input_shape", "ratio_whole", "ratio_shape"):
            row[f"{column}_median"] = x[column].median()
            row[f"{column}_q1"] = x[column].quantile(0.25)
            row[f"{column}_q3"] = x[column].quantile(0.75)
        summary.append(row)
    return {"per_date": per_date, "summary": pd.DataFrame(summary)[COLUMNS["summary"]]}


@pytest.mark.parametrize("name", ["per_date", "summary"])
def test_u6_every_stored_column_follows_from_the_stored_inputs_joined_by_key(name, stored, wanted):
    assert_agree(wanted[name], stored[name], KEYS[name])


def test_the_u6_comparison_catches_one_changed_value(stored, wanted):
    corrupted = stored["per_date"].copy()
    corrupted.loc[17, "ratio_shape"] *= 1 + 1e-11
    with pytest.raises(AssertionError, match="ratio_shape"):
        assert_agree(wanted["per_date"], corrupted, ROW_KEY)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    outs = [tmp_path_factory.mktemp("mechanism_own") for _ in range(2)]
    for out in outs:
        run_mechanism_own.main(out)
    return outs


def test_u6_two_runs_of_the_script_write_the_same_bytes(runs):
    for file in FILES.values():
        assert (runs[0] / file).read_bytes() == (runs[1] / file).read_bytes(), file


def test_a_fresh_run_agrees_with_the_stored_files(runs, stored):
    # relative, not bytes: CI runs on another platform
    for name, file in FILES.items():
        assert_agree(read_csv(runs[0] / file), stored[name], KEYS[name])


def one_month(inputs, variant="centred", date="1979-07"):
    return {
        name: frame[(frame["variant"] == variant) & (frame["date"] == date)].copy()
        for name, frame in inputs.items()
    }


def test_u_with_p_squared_for_p_cubed_fails_u3(inputs, monkeypatch):
    month = one_month(inputs)
    run_mechanism_own.gate_u3(run_mechanism_own.tables(**month)["per_date"])

    def p_squared(g, d2):
        g = np.asarray(g, dtype=float)
        return float(np.sum(g) ** 2 / (g.size**2 * d2))

    monkeypatch.setattr(mechanism, "uniform_share", p_squared)
    with pytest.raises(SystemExit, match="U3 fails at 49_industries centred lw_identity long_only 1979-07"):
        run_mechanism_own.gate_u3(run_mechanism_own.tables(**month)["per_date"])


def test_row_sums_taken_from_the_other_target_fail_u4(inputs, second_route):
    sums = inputs["row_sums"]
    other = sums[sums["target"] == "const_corr"].assign(target="identity")
    per_date = run_mechanism_own.tables(other, inputs["mechanism_per_date"], inputs["extension"])["per_date"]
    assert len(per_date) == 2260
    assert u4_misses(per_date, second_route).min() > U4_TOL
