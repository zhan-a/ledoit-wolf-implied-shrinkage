# Extension tests, one per criterion in TARGETS.md T8, with the algebra of 9.10.

import numpy as np
import pytest

from covest import estimators, implied, optimize
from covest.optimize import KKT_TOL


def spd(p, seed):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((p, p))
    return A @ A.T / p + np.eye(p) * 0.15


def setup(p=30, n=60, seed=7, estimator="lw_identity", require_binding=True):
    """One rebalance's worth of objects: S, Sigma_hat, the long-only solve, Sigma_tilde, targets.

    At p = 30, n = 60, seed 7 the long-only optimum has binding constraints for all four estimators
    (11, 3, 3 and 2 of them). With none, lambda = 0 and the tests of the constraint's effect pass
    vacuously, hence the assertion at the end.
    """
    rng = np.random.default_rng(seed)
    Sigma = spd(p, seed)
    X = rng.multivariate_normal(np.zeros(p), Sigma, size=n)
    X = X - X.mean(axis=0)
    S = estimators.sample_cov(X)
    Sigma_hat = S if estimator == "sample" else getattr(estimators, estimator)(X)[0]
    sol = optimize.gmv_long_only(Sigma_hat)
    active = implied.active_set(sol["w"])
    Sigma_tilde = implied.implied_covariance(Sigma_hat, sol["lam"], active, sol["w"], sol["delta"])
    identity_target = np.eye(p) * np.trace(S) / p
    F, _ = estimators.const_corr_target(X)
    if require_binding and not (active.any() and sol["lam"].max() > KKT_TOL):
        raise AssertionError(
            f"{estimator}: no constraint binds at p={p}, n={n}, seed={seed}, so every test of the "
            "constraint's effect would pass by doing nothing"
        )
    return {
        "X": X, "S": S, "Sigma_hat": Sigma_hat, "Sigma_tilde": Sigma_tilde, "sol": sol,
        "targets": {"identity": identity_target, "const_corr": F}, "p": p,
    }


# ----------------------------------------------------------------- T8.1 the self-oracle


@pytest.mark.parametrize("estimator", ["sample", "lw_identity", "lw_const_corr", "oas"])
def test_the_unconstrained_optimum_of_sigma_tilde_is_the_constrained_optimum(estimator):
    # T8.1, JM Proposition 1. A bare solve: Sigma_tilde is indefinite in general, and
    # gmv_closed_form's guard is scoped to the engine (9.6)
    d = setup(estimator=estimator)
    ones = np.ones(d["p"])
    z = np.linalg.solve(d["Sigma_tilde"], ones)
    np.testing.assert_allclose(z / z.sum(), d["sol"]["w"], atol=1e-6)


def test_the_binding_set_is_non_empty_so_the_oracle_is_not_vacuous():
    d = setup()
    assert d["sol"]["lam"].max() > KKT_TOL
    assert implied.active_set(d["sol"]["w"]).sum() >= 1


def test_doubling_lambda_breaks_the_self_oracle():
    d = setup()
    ones = np.ones(d["p"])
    bad = d["Sigma_hat"] - 2 * (np.outer(d["sol"]["lam"], ones) + np.outer(ones, d["sol"]["lam"]))
    z = np.linalg.solve(bad, ones)
    assert np.abs(z / z.sum() - d["sol"]["w"]).max() > 1e-3


# -------------------------------------------------------------- T8.2 the elementwise check


def test_sigma_tilde_matches_its_definition_entry_by_entry():
    # T8.2: an argmin is blind to an added c*11', so the matrix itself is compared
    d = setup()
    lam = d["sol"]["lam"]
    expected = np.array(
        [[d["Sigma_hat"][i, j] - lam[i] - lam[j] for j in range(d["p"])] for i in range(d["p"])]
    )
    np.testing.assert_allclose(d["Sigma_tilde"], expected, rtol=1e-14, atol=1e-16)


def test_a_permuted_lambda_is_caught_only_because_the_mask_comes_from_the_weights():
    # 9.8: on a correct solve the two masks agree, so only a wrong lambda separates them
    d = setup()
    w, lam = d["sol"]["w"], d["sol"]["lam"]
    from_weights = implied.active_set(w)
    assert np.array_equal(from_weights, lam > implied.ACTIVE_TOL), "they agree on a correct solve"

    permuted = np.roll(lam, 1)
    with pytest.raises(ValueError, match="complementary slackness"):
        implied.implied_covariance(d["Sigma_hat"], permuted, from_weights, w, d["sol"]["delta"])

    # a mask from the permuted lambda satisfies "lambda is zero off the mask" by construction,
    # so that check would pass and the permutation go unnoticed
    from_permuted = permuted > implied.ACTIVE_TOL
    assert np.abs(permuted[~from_permuted]).max() <= implied.ACTIVE_TOL


def test_a_mask_that_disagrees_with_the_weights_is_rejected():
    d = setup()
    wrong = implied.active_set(d["sol"]["w"]).copy()
    wrong[int(np.argmax(d["sol"]["w"]))] = True
    with pytest.raises(ValueError, match="does not match the weights"):
        implied.implied_covariance(
            d["Sigma_hat"], d["sol"]["lam"], wrong, d["sol"]["w"], d["sol"]["delta"]
        )


def test_a_multiplier_on_an_inactive_constraint_is_refused():
    d = setup()
    lam = d["sol"]["lam"].copy()
    inactive = np.flatnonzero(~implied.active_set(d["sol"]["w"]))
    lam[inactive[0]] = 0.5
    with pytest.raises(ValueError, match="complementary slackness"):
        implied.implied_covariance(
            d["Sigma_hat"], lam, implied.active_set(d["sol"]["w"]), d["sol"]["w"], d["sol"]["delta"]
        )


# ------------------------------------------------------- T8.3 the nine identities of 9.10


@pytest.mark.parametrize("estimator", ["sample", "lw_identity", "lw_const_corr", "oas"])
@pytest.mark.parametrize("which", ["identity", "const_corr"])
def test_the_decomposition_holds_on_every_row(estimator, which):
    # 9.10 item 1
    d = setup(estimator=estimator)
    r = implied.implied_intensities(d["Sigma_tilde"], d["Sigma_hat"], d["S"], d["targets"][which])
    assert r["rho_total"] == pytest.approx(r["rho_input"] + r["rho_constraint"], abs=1e-12)


def test_the_residual_is_one_minus_cos_squared():
    # 9.10 item 2, Pythagoras
    d = setup()
    r = implied.implied_intensities(d["Sigma_tilde"], d["Sigma_hat"], d["S"], d["targets"]["identity"])
    assert r["residual_total"] == pytest.approx(1 - r["cos_theta"] ** 2, abs=1e-12)


@pytest.mark.parametrize("r", [0.0, 0.25, 1.0, 1.4, -0.3])
def test_a_point_on_the_line_projects_to_its_own_coefficient(r):
    # 9.10 item 3
    d = setup()
    T = d["targets"]["identity"]
    on_line = (1 - r) * d["S"] + r * T
    got = implied.implied_intensities(d["Sigma_tilde"], on_line, d["S"], T)
    assert got["rho_input"] == pytest.approx(r, abs=1e-12)
    assert got["residual_input"] == pytest.approx(0.0, abs=1e-20)


def test_the_endpoints_project_exactly():
    # 9.10 item 4
    d = setup()
    T = d["targets"]["identity"]
    at_s = implied.implied_intensities(d["Sigma_tilde"], d["S"], d["S"], T)
    at_t = implied.implied_intensities(d["Sigma_tilde"], T, d["S"], T)
    assert at_s["rho_input"] == 0.0
    assert at_t["rho_input"] == pytest.approx(1.0, abs=1e-14)


def test_zero_multipliers_give_exactly_zero_constraint_move():
    # 9.10 item 5, and linearity in lambda
    d = setup()
    T = d["targets"]["identity"]
    r0 = implied.implied_intensities(d["Sigma_hat"], d["Sigma_hat"], d["S"], T)
    assert r0["rho_constraint"] == 0.0

    ones = np.ones(d["p"])
    lam = d["sol"]["lam"]
    halved = d["Sigma_hat"] - 0.5 * (np.outer(lam, ones) + np.outer(ones, lam))
    full = implied.implied_intensities(d["Sigma_tilde"], d["Sigma_hat"], d["S"], T)["rho_constraint"]
    half = implied.implied_intensities(halved, d["Sigma_hat"], d["S"], T)["rho_constraint"]
    assert half == pytest.approx(full / 2, rel=1e-12)


@pytest.mark.parametrize("which", ["identity", "const_corr"])
def test_the_closed_form_agrees_with_the_projection(which):
    # 9.10 item 6
    d = setup()
    T = d["targets"][which]
    r = implied.implied_intensities(d["Sigma_tilde"], d["Sigma_hat"], d["S"], T)
    closed = implied.rho_constraint_closed_form(d["S"], T, d["sol"]["lam"])
    assert closed == pytest.approx(r["rho_constraint"], rel=1e-12)


def test_scaling_everything_including_lambda_leaves_the_intensities_fixed():
    # 9.10 item 7: lambda carries the same units as Sigma, so it must scale with it
    d = setup()
    T = d["targets"]["identity"]
    c = 1e-4
    base = implied.implied_intensities(d["Sigma_tilde"], d["Sigma_hat"], d["S"], T)
    scaled = implied.implied_intensities(
        c * d["Sigma_tilde"], c * d["Sigma_hat"], c * d["S"], c * T
    )
    for key in ("rho_input", "rho_constraint", "rho_total"):
        assert scaled[key] == pytest.approx(base[key], rel=1e-10)


def test_scaling_without_lambda_moves_the_constraint_term_by_one_over_c():
    # 9.10 item 7's second half: the units check that catches a lambda left unscaled
    d = setup()
    T = d["targets"]["identity"]
    c = 4.0
    ones = np.ones(d["p"])
    lam = d["sol"]["lam"]
    wrong_tilde = c * d["Sigma_hat"] - (np.outer(lam, ones) + np.outer(ones, lam))
    base = implied.implied_intensities(d["Sigma_tilde"], d["Sigma_hat"], d["S"], T)["rho_constraint"]
    got = implied.implied_intensities(wrong_tilde, c * d["Sigma_hat"], c * d["S"], c * T)["rho_constraint"]
    assert got == pytest.approx(base / c, rel=1e-10)


def test_an_added_constant_matrix_moves_the_intensity_even_though_it_cannot_move_the_argmin():
    # 9.10 item 8: c*11' is invisible to any argmin, so an argmin in disguise fails here
    d = setup()
    T = d["targets"]["identity"]
    ones = np.ones(d["p"])
    c = 0.01
    perturbed = d["Sigma_tilde"] + c * np.outer(ones, ones)

    base = implied.implied_intensities(d["Sigma_tilde"], d["Sigma_hat"], d["S"], T)
    moved = implied.implied_intensities(perturbed, d["Sigma_hat"], d["S"], T)
    assert abs(moved["rho_constraint"] - base["rho_constraint"]) > 1e-6

    za = np.linalg.solve(d["Sigma_tilde"], ones)
    zb = np.linalg.solve(perturbed, ones)
    np.testing.assert_allclose(za / za.sum(), zb / zb.sum(), atol=1e-8)


def test_on_the_constant_correlation_line_the_diagonal_does_not_matter():
    # 9.10 item 9: F_ii = S_ii, so including or excluding the diagonal agrees to 1e-15 relative
    d = setup()
    F = d["targets"]["const_corr"]
    D = F - d["S"]
    assert np.abs(np.diag(D)).max() < 1e-15 * np.abs(np.diag(d["S"])).max()
    off = D.copy()
    np.fill_diagonal(off, 0.0)
    assert implied.norm_sq(off) == pytest.approx(implied.norm_sq(D), rel=1e-15)


@pytest.mark.parametrize(
    "estimator,which",
    [("lw_identity", "identity"), ("oas", "identity"), ("lw_const_corr", "const_corr")],
)
def test_rho_input_recovers_the_estimators_own_intensity_exactly(estimator, which):
    """Each estimator here is Sigma_hat = (1-r)S + rT, so Sigma_hat - S = rD lies exactly along D.
    """
    d = setup(estimator=estimator)
    X = d["X"]
    _, reported = getattr(estimators, estimator)(X)
    r = implied.implied_intensities(d["Sigma_tilde"], d["Sigma_hat"], d["S"], d["targets"][which])
    assert r["rho_input"] == pytest.approx(reported, rel=1e-12)
    assert r["residual_input"] == pytest.approx(0.0, abs=1e-24)


def test_the_tie_is_told_apart_by_the_residual_and_not_by_the_coefficient():
    """Projecting the identity-shrunk matrix onto the constant-correlation direction gives 0.4532
    against the reported 0.4529. The residual separates them: 6e-2 off the wrong line, 4e-32 off the
    right one; hence 9.10's residual beside every rho.
    """
    d = setup(estimator="lw_identity")
    _, reported = estimators.lw_identity(d["X"])
    matched = implied.implied_intensities(
        d["Sigma_tilde"], d["Sigma_hat"], d["S"], d["targets"]["identity"]
    )
    mismatched = implied.implied_intensities(
        d["Sigma_tilde"], d["Sigma_hat"], d["S"], d["targets"]["const_corr"]
    )
    assert abs(mismatched["rho_input"] - reported) / reported < 1e-2
    assert matched["residual_input"] < 1e-24
    assert mismatched["residual_input"] > 1e-3


# --------------------------------------------------------- T8.3's anchor, T8.5 degeneracy


def test_the_sample_row_is_the_anchor_of_the_decomposition():
    # T8.3: Sigma_hat = S there, so rho_input is exactly 0 and constraint equals total
    d = setup(estimator="sample")
    for which in ("identity", "const_corr"):
        r = implied.implied_intensities(d["Sigma_tilde"], d["Sigma_hat"], d["S"], d["targets"][which])
        assert r["rho_input"] == 0.0
        assert r["rho_constraint"] == r["rho_total"]
    # S = [[9/100, 9/250, 0], [9/250, 9/400, 0], [0, 0, 1/25]]: the unconstrained GMV shorts
    # asset 1; the long-only optimum is w = (0, 16/25, 9/25) with nu = w'Sw = 9/625 and
    # lam = Sw - nu 1 = (27/3125, 0, 0). On the identity target m = tr(S)/3 = 61/1200 and
    # ||D||^2 = 30277/18000000, so rho_constraint = 2 lam_1 (sum_i S_i1 - m) / (3 ||D||^2)
    # = 194832/756925 and residual_total = 159923/363324
    S3 = np.array([[0.09, 0.036, 0.0], [0.036, 0.0225, 0.0], [0.0, 0.0, 0.04]])
    w3 = np.array([0.0, 16 / 25, 9 / 25])
    lam3 = np.array([27 / 3125, 0.0, 0.0])
    np.testing.assert_allclose(S3 @ w3 - lam3, np.full(3, 9 / 625), atol=1e-15)
    T3 = np.eye(3) * np.trace(S3) / 3
    tilde3 = implied.implied_covariance(S3, lam3, implied.active_set(w3), w3, np.zeros(3))
    r3 = implied.implied_intensities(tilde3, S3, S3, T3)
    assert r3["rho_constraint"] == pytest.approx(194832 / 756925, rel=1e-12)
    assert r3["residual_total"] == pytest.approx(159923 / 363324, rel=1e-12)
    assert implied.rho_constraint_closed_form(S3, T3, lam3) == pytest.approx(194832 / 756925, rel=1e-12)


def test_a_degenerate_target_reports_null_rather_than_a_ratio():
    # T8.5: ||D||^2 = 0, so no line exists
    d = setup()
    r = implied.implied_intensities(d["Sigma_tilde"], d["Sigma_hat"], d["S"], d["S"])
    assert r["d2"] == 0.0
    for key in ("rho_input", "rho_constraint", "rho_total", "cos_theta"):
        assert r[key] is None


def test_values_outside_the_unit_interval_are_returned_not_clipped():
    # T8.5
    d = setup()
    T = d["targets"]["identity"]
    beyond = d["S"] + 3.0 * (T - d["S"])
    r = implied.implied_intensities(beyond, d["S"], d["S"], T)
    assert r["rho_total"] == pytest.approx(3.0, rel=1e-12)


def test_the_marginal_reading_is_reported_and_differs_from_the_headline():
    # 9.12 item 5: computed beside the headline, which stays anchored at S
    d = setup()
    r = implied.implied_intensities(d["Sigma_tilde"], d["Sigma_hat"], d["S"], d["targets"]["identity"])
    assert r["rho_marginal"] is not None
    assert r["rho_marginal"] != pytest.approx(r["rho_constraint"], rel=1e-6)


def test_require_uncapped_passes_when_no_cap_binds():
    implied.require_uncapped(np.zeros(4))
    implied.require_uncapped(np.array([0.0, implied.ACTIVE_TOL / 2, 0.0]))


def test_require_uncapped_refuses_an_active_cap():
    delta = np.array([0.0, 0.4, 0.0])
    with pytest.raises(implied.UpperBoundedWeightsNotSupported) as exc:
        implied.require_uncapped(delta)
    msg = str(exc.value)
    assert "four-term" in msg
    assert "2019" in msg
    assert "TARGETS.md T8.4" in msg


def test_require_uncapped_refuses_a_negative_multiplier_too():
    with pytest.raises(implied.UpperBoundedWeightsNotSupported):
        implied.require_uncapped(np.array([0.0, -0.4, 0.0]))


def test_active_tol_is_not_tighter_than_the_solver():
    # a threshold below the solver's own accuracy raises on correct solves
    from covest.optimize import KKT_TOL

    assert implied.ACTIVE_TOL == KKT_TOL


def test_implied_covariance_guards_before_anything_else():
    S = np.eye(3)
    with pytest.raises(implied.UpperBoundedWeightsNotSupported):
        implied.implied_covariance(
            S, lam=np.zeros(3), active=np.zeros(3, dtype=bool), w=np.full(3, 1 / 3),
            delta=np.array([0.0, 0.7, 0.0]),
        )
    with pytest.raises(ValueError, match="mismatched shapes"):
        implied.inner(np.eye(2), np.eye(3))


def test_what_a_round_trip_can_and_cannot_catch_under_a_cap():
    """The capped case's oracle boundary (TARGETS.md T8.4).

    A GMV round-trip catches the two-term Sigma-tilde applied where a cap binds, but is blind to the
    fourth term, c*11', which leaves every argmin unchanged; that is the term the 2003 paper
    omitted, so the elementwise oracle stays mandatory.
    """
    rng = np.random.default_rng(11)
    p_ = 12
    A = rng.standard_normal((p_, p_))
    Sigma = A @ A.T / p_ + np.eye(p_) * 0.15
    cap = 0.12
    r = optimize.gmv_long_only(Sigma, w_upper=cap)
    w, lam, delta = r["w"], r["lam"], r["delta"]
    assert (delta > KKT_TOL).sum() >= 2, "caps must bind, else the capped case is not exercised"
    assert (lam > KKT_TOL).sum() >= 1, "a lower bound must bind too"

    ones = np.ones(p_)
    L = np.outer(lam, ones) + np.outer(ones, lam)
    Dl = np.outer(delta, ones) + np.outer(ones, delta)
    fourth = 2 * cap * float(delta @ ones) * np.outer(ones, ones)

    def round_trip(S_tilde):
        z = np.linalg.solve(S_tilde, ones)
        return float(np.abs(z / z.sum() - w).max())

    assert round_trip(Sigma + Dl - L - fourth) < 1e-9
    assert round_trip(Sigma + Dl - L) < 1e-9
    assert round_trip(Sigma - L) > 1e-2

    # the guard refuses the whole case: no elementwise oracle exists for it
    with pytest.raises(implied.UpperBoundedWeightsNotSupported):
        implied.implied_covariance(Sigma, lam, implied.active_set(w), w, delta)
