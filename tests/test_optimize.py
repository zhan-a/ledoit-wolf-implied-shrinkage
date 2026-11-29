# Optimizer tests, one per criterion in TARGETS.md T6, with the solver facts of section 7

import numpy as np
import pytest

from covest import optimize
from covest.optimize import KKT_TOL

SHAPES = [(5, 11), (12, 3), (30, 7)]


def random_spd(p, seed, condition=None):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((p, p))
    S = A @ A.T / p + np.eye(p) * 0.05
    if condition is not None:
        eig, vec = np.linalg.eigh(S)
        eig = np.linspace(1.0, float(condition), p)[::-1]
        S = vec @ np.diag(eig) @ vec.T
        S = (S + S.T) / 2
    return S


def test_closed_form_weights_sum_to_one():
    # T6.1
    for p, seed in SHAPES:
        w = optimize.gmv_closed_form(random_spd(p, seed))
        assert w.sum() == pytest.approx(1.0, abs=1e-12)


def test_closed_form_on_a_diagonal_matrix_is_inverse_variance():
    # T6.1: uncorrelated, so weight follows 1/variance
    var = np.array([0.04, 0.01, 0.25, 0.09])
    w = optimize.gmv_closed_form(np.diag(var))
    expected = (1 / var) / (1 / var).sum()
    np.testing.assert_allclose(w, expected, rtol=1e-12)


def test_closed_form_hand_computed_2x2():
    # T6.1: the volatile asset is shorted
    Sigma = np.array([[0.09, 0.036], [0.036, 0.0225]])
    np.testing.assert_allclose(optimize.gmv_closed_form(Sigma), [-1 / 3, 4 / 3], rtol=1e-12)


def test_qp_without_the_nonnegativity_constraint_reproduces_the_closed_form():
    # T6.2
    for p, seed, cond in [(5, 11, None), (12, 3, None), (30, 7, None), (20, 5, 1e3)]:
        Sigma = random_spd(p, seed, condition=cond)
        qp = optimize.solve_qp(Sigma, nonneg=False)
        np.testing.assert_allclose(qp["w"], optimize.gmv_closed_form(Sigma), atol=KKT_TOL)


def test_long_only_solution_satisfies_its_kkt_conditions():
    # T6.3
    for p, seed in SHAPES:
        r = optimize.gmv_long_only(random_spd(p, seed))
        res = optimize.kkt_residuals(random_spd(p, seed), r["w"], r["lam"], r["delta"], r["nu"])
        assert max(res.values()) < KKT_TOL, res


def test_long_only_binds_somewhere_so_the_test_is_not_vacuous():
    r = optimize.gmv_long_only(random_spd(30, 7))
    assert (r["w"] < KKT_TOL).sum() >= 1
    assert r["lam"].max() > KKT_TOL


def test_a_second_solver_agrees():
    # T6.4
    for p, seed in SHAPES:
        Sigma = random_spd(p, seed)
        a = optimize.gmv_long_only(Sigma)["w"]
        b = optimize.gmv_long_only_independent(Sigma)["w"]
        assert np.abs(a - b).max() < 1e-5


def test_osqp_agrees_with_clarabel_at_the_pinned_settings():
    # T6.7: the solver defaults are too loose
    for p, seed in SHAPES:
        Sigma = random_spd(p, seed)
        a = optimize.gmv_long_only(Sigma, solver="CLARABEL")["w"]
        b = optimize.gmv_long_only(Sigma, solver="OSQP")["w"]
        assert np.abs(a - b).max() < 1e-5


def test_multiplier_scaling_is_jagannathan_mas_not_twice_it():
    # T6.5 self-oracle; holds only for the half-objective multiplier
    for p, seed in SHAPES:
        Sigma = random_spd(p, seed)
        r = optimize.gmv_long_only(Sigma)
        lam = r["lam"]
        S_tilde = Sigma - (np.outer(lam, np.ones(p)) + np.outer(np.ones(p), lam))
        z = np.linalg.solve(S_tilde, np.ones(p))
        np.testing.assert_allclose(z / z.sum(), r["w"], atol=1e-6)


def test_doubling_lambda_breaks_the_self_oracle():
    # T6.5: a doubled lambda passes every other test
    Sigma = random_spd(30, 7)
    r = optimize.gmv_long_only(Sigma)
    lam = 2 * r["lam"]
    p = Sigma.shape[0]
    S_tilde = Sigma - (np.outer(lam, np.ones(p)) + np.outer(np.ones(p), lam))
    z = np.linalg.solve(S_tilde, np.ones(p))
    assert np.abs(z / z.sum() - r["w"]).max() > 1e-3


def test_a_cap_produces_delta_and_its_slackness_holds():
    # a cap, so require_uncapped guards something reachable
    Sigma = random_spd(12, 3)
    cap = 0.12
    r = optimize.gmv_long_only(Sigma, w_upper=cap)
    res = optimize.kkt_residuals(Sigma, r["w"], r["lam"], r["delta"], r["nu"], w_upper=cap)
    assert max(res.values()) < KKT_TOL, res
    assert r["w"].max() <= cap + KKT_TOL
    assert r["delta"].max() > KKT_TOL, "the cap must actually bind for this test to mean anything"


def test_a_non_positive_definite_matrix_raises_rather_than_being_patched():
    # T6.6: no ridge, no pinv, diagnose instead
    Sigma = np.array([[1.0, 1.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="not positive definite"):
        optimize.gmv_closed_form(Sigma)
    with pytest.raises(ValueError, match="not positive definite"):
        optimize.gmv_long_only(Sigma)


def test_weights_do_not_depend_on_the_scale_of_sigma():
    Sigma = random_spd(12, 3)
    a = optimize.gmv_long_only(Sigma)
    b = optimize.gmv_long_only(Sigma * 1e-4)
    np.testing.assert_allclose(a["w"], b["w"], atol=1e-8)
    np.testing.assert_allclose(a["lam"] * 1e-4, b["lam"], atol=1e-10)


# T6.3
def test_kkt_residuals_reports_large_residuals_on_a_wrong_solution():
    Sigma = random_spd(12, 3)
    r = optimize.gmv_long_only(Sigma)
    good = optimize.kkt_residuals(Sigma, r["w"], r["lam"], r["delta"], r["nu"])
    assert max(good.values()) < KKT_TOL

    bad = optimize.kkt_residuals(Sigma, r["w"] * 1.5, r["lam"], r["delta"], r["nu"])
    assert bad["budget"] > 0.4

    # Both indices before mutating: taking argmin afterwards picks the element just decremented
    # and undoes it
    w = r["w"].copy()
    hi, lo = int(np.argmax(w)), int(np.argmin(w))
    w[hi] -= 0.5
    w[lo] += 0.5
    assert w.sum() == pytest.approx(1.0, abs=1e-12), "the budget must stay satisfied"
    assert optimize.kkt_residuals(Sigma, w, r["lam"], r["delta"], r["nu"])["nonneg"] > 0.1

    assert optimize.kkt_residuals(Sigma, r["w"], -np.abs(r["lam"]) - 1.0, r["delta"], r["nu"])["lam_sign"] > 0.9

    lam = r["lam"].copy()
    lam[int(np.argmax(r["w"]))] = 1.0
    assert optimize.kkt_residuals(Sigma, r["w"], lam, r["delta"], r["nu"])["slack_lam"] > 0.01

    permuted = np.roll(r["w"], 1)
    assert optimize.kkt_residuals(Sigma, permuted, r["lam"], r["delta"], r["nu"])["stationarity"] > KKT_TOL
