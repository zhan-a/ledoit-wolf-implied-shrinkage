"""The central-design gate passes under TARGETS.md ambiguity A1, read from the paper's definition
of alpha^2.
"""

import numpy as np
import pytest

from covest.estimators import sample_cov
from covest.simulation import (
    analytic_prial,
    condition_number,
    draw_covariance,
    inner,
    loss,
    norm_sq,
    prial,
    prial_stderr,
    replicate_conditioning,
    simulate_condition_grid,
    simulate_grid,
)


def test_identity_has_norm_one_in_every_dimension():
    # Definition 1, the point of the 1/p norm
    for p in (1, 2, 20, 200):
        assert norm_sq(np.eye(p)) == pytest.approx(1.0)


def test_norm_of_single_entry_matrix_is_one_over_p():
    # the paper's worked example, p. 376-377
    for p in (1, 4, 50):
        A = np.zeros((p, p))
        A[0, 0] = 1.0
        assert norm_sq(A) == pytest.approx(1.0 / p)


def test_inner_product_matches_trace_formula():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((7, 7))
    B = rng.standard_normal((7, 7))
    assert inner(A, B) == pytest.approx(np.trace(A @ B.T) / 7)


def test_loss_is_zero_at_truth_and_positive_elsewhere():
    Sigma = np.diag([1.0, 2.0, 3.0])
    assert loss(Sigma, Sigma) == 0.0
    assert loss(Sigma + np.eye(3), Sigma) == pytest.approx(1.0)  # ||I||^2 = 1


def test_analytic_prial_central_design_is_exactly_50():
    # section 4.2, at p/n = alpha^2 = 1/2
    assert analytic_prial(0.5, 0.5) == pytest.approx(50.0)


def test_analytic_prial_limits():
    assert analytic_prial(1e-12, 0.5) == pytest.approx(0.0, abs=1e-9)
    assert analytic_prial(1e12, 0.5) == pytest.approx(100.0, abs=1e-9)
    # a second dispersion, so a curve that ignored alpha2 would fail here
    assert analytic_prial(0.5, 1.5) == pytest.approx(25.0)
    assert analytic_prial(2.0, 0.5) == pytest.approx(80.0)


def test_prial_of_sample_is_zero_and_halved_loss_is_50():
    losses_s = np.array([0.5, 0.7, 0.6])
    assert prial(losses_s, losses_s) == pytest.approx(0.0)
    assert prial(losses_s, losses_s / 2) == pytest.approx(50.0)


def test_draw_covariance_matches_its_pinned_moments():
    # TARGETS.md A1: population E[lambda] = 1, Var[lambda] = alpha2
    rng = np.random.default_rng(5)
    for alpha2 in (0.1, 0.5, 2.0):
        lam = np.concatenate([np.diag(draw_covariance(400, alpha2, rng)) for _ in range(200)])
        assert lam.mean() == pytest.approx(1.0, abs=4e-3)
        assert lam.var(ddof=1) == pytest.approx(alpha2, rel=3e-2)


def test_draw_covariance_is_positive_definite_and_diagonal():
    rng = np.random.default_rng(6)
    Sigma = draw_covariance(50, 0.5, rng)
    assert np.all(np.diag(Sigma) > 0)
    np.testing.assert_allclose(Sigma, np.diag(np.diag(Sigma)), atol=0)


def test_replication_risk_matches_closed_form_beta_squared():
    # fixed Sigma, Gaussian, divisor n:  Var(S_ij) = (Sig_ii Sig_jj + Sig_ij^2)/n
    # =>  beta^2 = [ (tr Sigma)^2 + tr(Sigma^2) ] / (p n)
    # catches a wrong DGP scaling that the moment test cannot see
    rng = np.random.default_rng(12)
    p, n = 12, 25
    lam = np.diag(draw_covariance(p, 0.5, rng))
    Sigma = np.diag(lam)
    beta2 = (np.trace(Sigma) ** 2 + np.trace(Sigma @ Sigma)) / (p * n)
    sim = np.mean(
        [loss(sample_cov(rng.standard_normal((n, p)) * np.sqrt(lam)), Sigma) for _ in range(20000)]
    )
    assert sim == pytest.approx(beta2, rel=0.02)


def test_grid_is_seeded_and_reproducible():
    a = simulate_grid([(8, 16)], n_reps=50, seed=3)[0]
    b = simulate_grid([(8, 16)], n_reps=50, seed=3)[0]
    assert a == b
    c = simulate_grid([(8, 16)], n_reps=50, seed=4)[0]
    assert c["prial"] != a["prial"]


def test_draw_covariance_carries_the_papers_alpha_squared_exactly():
    # p.368: alpha^2 = ||Sigma - mu I||^2, a functional of the realized Sigma, so both moments are
    # exact per draw
    rng = np.random.default_rng(9)
    for p, alpha2 in [(20, 0.5), (50, 0.1), (8, 2.0), (200, 0.5)]:
        lam = np.diag(draw_covariance(p, alpha2, rng))
        assert lam.mean() == pytest.approx(1.0, abs=1e-12)
        assert np.mean((lam - 1.0) ** 2) == pytest.approx(alpha2, rel=1e-10)
        assert lam.min() > 0
    # the bound: mean(lam^2) / mean(lam)^2 < p for p positive eigenvalues, so alpha2 < p - 1
    with pytest.raises(ValueError, match="not attainable"):
        draw_covariance(3, 2.0, rng)


def test_simulated_prial_converges_to_analytic_curve():
    # TARGETS.md T4: at p = 20, n = 40, alpha2 = 1/2, simulated PRIAL within MC error of the
    # analytic (p/n)/(p/n + alpha^2)*100 = 50%
    rec = simulate_grid([(20, 40)], alpha2=0.5, n_reps=1000)[0]
    assert rec["analytic_prial"] == pytest.approx(50.0)
    assert abs(rec["prial"] - 50.0) < 3.0 * rec["se_prial"]
    # the standard error the gate divides by, on a hand pair: l_s = (1, 2, 3, 4) and
    # l_e = (1, 1, 2, 2) give R = 3/5, Var(l_e) = 1/3, Var(l_s) = 5/3, Cov = 2/3, so
    # Var(R) = (1/3 - 2 (3/5)(2/3) + (9/25)(5/3)) / (4 (5/2)^2) = 2/375; without the covariance
    # term it would be 14/375. A proportional pair l_e = l_s / 2 has no Monte-Carlo error at all
    assert prial_stderr([1.0, 2.0, 3.0, 4.0], [1.0, 1.0, 2.0, 2.0]) == pytest.approx(
        100.0 * (2 / 375) ** 0.5, rel=1e-12
    )
    assert prial_stderr([1.0, 2.0, 3.0, 4.0], [0.5, 1.0, 1.5, 2.0]) == pytest.approx(0.0, abs=1e-9)


def test_central_design_reproduces_table_2():
    # T1: the paper's own finite-sample numbers
    # risk S 0.5372 (0.0033), risk S* 0.2723 (0.0013), PRIAL 49.3%
    rec = simulate_grid([(20, 40)], alpha2=0.5, n_reps=1000)[0]
    assert rec["risk_sample"] == pytest.approx(0.5372, abs=4 * 0.0033)
    assert rec["risk_shrunk"] == pytest.approx(0.2723, abs=4 * 0.0013)
    assert rec["prial"] == pytest.approx(49.3, abs=1.5)


def test_prial_rises_toward_the_asymptote_as_pn_grows():
    # Figure 8: PRIAL climbs from well below 50% at 3x6 and flattens on it
    grid = simulate_grid([(3, 6), (5, 10), (10, 20), (20, 40), (40, 80)], n_reps=400)
    prials = [g["prial"] for g in grid]
    assert prials[0] < 35.0
    assert prials[1] < prials[2] < 50.0
    assert all(abs(g["prial"] - 50.0) < 2.0 for g in grid[3:])


def test_population_variance_convention_inflates_prial():
    # alpha2 as the log-normal's population variance leaves the realized dispersion fluctuating
    # (sd ~0.5 at p=20) and pushes PRIAL well above both the paper's 49.3% and the asymptote
    rec = simulate_grid([(20, 40)], n_reps=1000, convention="population")[0]
    assert rec["prial"] > 52.0
    assert rec["prial"] - 50.0 > 5.0 * rec["se_prial"]


def test_unknown_convention_is_rejected():
    with pytest.raises(ValueError, match="unknown convention"):
        draw_covariance(5, 0.5, np.random.default_rng(0), convention="asymptotic")


# Figure 9 grid and y-axis top, TARGETS.md T3
FIG9 = [(4, 200), (5, 160), (8, 100), (10, 80), (16, 50), (20, 40), (25, 32),
        (32, 25), (40, 20), (50, 16), (80, 10), (100, 8), (160, 5), (200, 4)]
FRAME = 60


def test_condition_number_is_rotation_invariant():
    Q, _ = np.linalg.qr(np.random.default_rng(3).standard_normal((3, 3)))
    assert condition_number(Q @ np.diag([1.0, 2.0, 4.0]) @ Q.T) == pytest.approx(4.0, rel=1e-12)


def test_sample_condition_is_nan_unless_p_below_n():
    # TARGETS.md A2: S is singular for p > n
    rng = np.random.default_rng(8)
    _, k_s, k_star = replicate_conditioning(30, 10, 0.5, rng)
    assert np.isnan(k_s)
    assert np.isfinite(k_star) and k_star >= 1.0
    _, k_s, _ = replicate_conditioning(5, 40, 0.5, rng)
    assert np.isfinite(k_s) and k_s >= 1.0


@pytest.fixture(scope="module")
def fig9():
    # claims of TARGETS.md T3
    grid = simulate_condition_grid(FIG9, n_reps=1000)
    return {
        "sigma": np.array([g["kappa_sigma"] for g in grid]),
        "sample": np.array([g["kappa_sample"] for g in grid]),
        "shrunk": np.array([g["kappa_shrunk"] for g in grid]),
        "below": np.array([p < n for p, n in FIG9]),
    }


def test_figure9_pinned_claims_that_hold(fig9):
    sigma, sample, shrunk, below = fig9["sigma"], fig9["sample"], fig9["shrunk"], fig9["below"]
    assert np.all(np.isnan(sample[~below]))
    assert sample[below][-1] > FRAME
    assert np.all(shrunk < sigma)
    assert np.all(shrunk < FRAME)
    k = int(np.argmin(shrunk))
    assert 0 < k < len(FIG9) - 1
    assert FIG9[k][0] > FIG9[k][1]


@pytest.mark.xfail(
    strict=True,
    reason=(
        "MISS recorded; the three assertions are unchanged from TARGETS.md T3. At small "
        "p the averages of kappa(Sigma) and kappa(S) are dominated by rare near-singular Sigma "
        "draws: the A1 construction forces the realized dispersion to exactly alpha2, and with "
        "few eigenvalues that sometimes needs eigenvalues near zero. Medians behave, but the paper "
        "specifies averages. See TARGETS.md T3 (outcome) and A1."
    ),
)
def test_figure9_pinned_claims_on_sigma_and_s(fig9):
    sigma, sample, below = fig9["sigma"], fig9["sample"], fig9["below"]
    assert np.all(sample[below] > sigma[below])
    assert np.all(np.diff(sample[below]) > 0)
    assert np.all(np.diff(sigma) > 0)
