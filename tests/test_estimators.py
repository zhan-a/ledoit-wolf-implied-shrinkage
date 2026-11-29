"""Estimator tests: sample_cov from the formula, and the TARGETS.md T4 oracle gate, lw_identity
against sklearn at rtol 1e-8 and atol 1e-10 on the estimate and 1e-10 on the intensity.

Oracles used here (and nowhere in src/): sklearn.covariance.LedoitWolf(assume_centered=True)
for lw_identity (ambiguity A3 in TARGETS.md sets the conventions: known zero mean, divisor n,
X as n x p), and the Lemma-3.4 k-loop reimplemented independently below for the eq-21 fast form.
"""

import pathlib
import sys

import numpy as np
import pytest
from sklearn.covariance import LedoitWolf
from sklearn.covariance import oas as sk_oas

from covest import estimators
from covest.estimators import (
    const_corr_target,
    lw_const_corr,
    lw_identity,
    lw_scalars,
    oas,
    sample_cov,
)

# spans p<n, p=n, p>n, tall and wide
SHAPES = [(40, 20), (30, 30), (20, 50), (100, 5), (6, 3), (10, 100)]


def test_sample_cov_hand_computed_2x2():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    expected = np.array([[5.0, 7.0], [7.0, 10.0]])  # X'X = [[10,14],[14,20]], /2
    np.testing.assert_allclose(sample_cov(X), expected)


def test_sample_cov_divisor_is_n_not_n_minus_1():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((40, 20))
    S = sample_cov(X)
    np.testing.assert_allclose(S, X.T @ X / 40, rtol=1e-14)


def test_sample_cov_symmetric_psd():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((30, 10))
    S = sample_cov(X)
    np.testing.assert_allclose(S, S.T, atol=1e-14)
    assert np.linalg.eigvalsh(S).min() >= -1e-12


@pytest.mark.parametrize("n,p", SHAPES)
def test_lw_identity_matches_sklearn_oracle(n, p):
    # the T4 gate: estimate at rtol 1e-8, atol 1e-10; intensity at 1e-10 (T4 requires ~1e-6)
    # assume_centered=True is the paper's convention (A3)
    rng = np.random.default_rng(20040 + n + 1000 * p)
    X = rng.standard_normal((n, p)) @ np.diag(rng.uniform(0.5, 2.0, size=p))
    S_star, rho = lw_identity(X)
    oracle = LedoitWolf(assume_centered=True).fit(X)
    np.testing.assert_allclose(S_star, oracle.covariance_, rtol=1e-8, atol=1e-10)
    assert abs(rho - oracle.shrinkage_) < 1e-10


def _b2_bar_kloop(X):
    # Lemma 3.4 (p. 379) literally, the independent check on eq-21
    # x_k is a row here, not a column
    n, p = X.shape
    S = X.T @ X / n
    total = 0.0
    for k in range(n):
        D = np.outer(X[k], X[k]) - S
        total += np.trace(D @ D.T) / p
    return total / n**2


@pytest.mark.parametrize("n,p", SHAPES)
def test_eq21_fast_form_matches_lemma34_kloop(n, p):
    rng = np.random.default_rng(21000 + n + 1000 * p)
    X = rng.standard_normal((n, p)) * rng.uniform(0.2, 3.0)
    fast = lw_scalars(X)["b2_bar"]
    loop = _b2_bar_kloop(X)
    np.testing.assert_allclose(fast, loop, rtol=1e-12)


def test_lw_scalars_hand_2x2_clip_binding():
    # hand-computed. X = [[1,0],[0,2]], so S = [[0.5,0],[0,2]], m = 1.25,
    # d2 = ((0.75)^2 + (0.75)^2)/2 = 0.5625,
    # b2_bar = (1/4) * (||[[0.5,0],[0,-2]]||^2 + ||[[-0.5,0],[0,2]]||^2)
    #        = (1/4) * (2.125 + 2.125) = 1.0625  > d2, so the Lemma-3.4 clip binds:
    # b2 = 0.5625, a2 = 0, rho = 1, S* = m*I exactly.
    X = np.array([[1.0, 0.0], [0.0, 2.0]])
    sc = lw_scalars(X)
    assert sc["m"] == pytest.approx(1.25, abs=1e-15)
    assert sc["d2"] == pytest.approx(0.5625, abs=1e-15)
    assert sc["b2_bar"] == pytest.approx(1.0625, abs=1e-15)
    assert sc["b2"] == pytest.approx(0.5625, abs=1e-15)
    assert sc["a2"] == pytest.approx(0.0, abs=1e-15)
    S_star, rho = lw_identity(X)
    assert rho == pytest.approx(1.0, abs=1e-15)
    np.testing.assert_allclose(S_star, 1.25 * np.eye(2), atol=1e-15)


def test_lw_identity_degenerate_d2_zero():
    # S = I exactly, so d2 = 0 and rho is undefined; set to 0, as in sklearn
    X = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
    S_star, rho = lw_identity(X)
    assert rho == 0.0
    np.testing.assert_allclose(S_star, np.eye(2), atol=1e-15)
    # sklearn reaches 0 by a different path, so assert it
    oracle = LedoitWolf(assume_centered=True).fit(X)
    assert oracle.shrinkage_ == 0.0
    np.testing.assert_allclose(oracle.covariance_, np.eye(2), atol=1e-15)


def test_lw_scalars_hand_3x2_norm_convention():
    # rho = b2/d2 is scale-invariant, so the sklearn oracle cannot see a consistently dropped /p;
    # the k-loop test and both hand fixtures can. This non-square shape alone separates /p from /n:
    # that swap passes the 2x2 fixture and the 30x30 k-loop case and fails here.
    # X = [[2,0],[0,1],[1,1]]: S = [[5/3,1/3],[1/3,2/3]], m = 7/6,
    # d2 = ||S - mI||^2 = (1/4 + 1/9 + 1/9 + 1/4)/2 = 13/36,
    # b2_bar = (1/9) * (55/18 + 28/18 + 13/18) = (1/9)(16/3) = 16/27  (k-loop, /p inside).
    X = np.array([[2.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    sc = lw_scalars(X)
    assert sc["m"] == pytest.approx(7 / 6, rel=1e-14)
    assert sc["d2"] == pytest.approx(13 / 36, rel=1e-14)
    assert sc["b2_bar"] == pytest.approx(16 / 27, rel=1e-14)
    assert sc["b2"] == pytest.approx(13 / 36, rel=1e-14)  # clip binds (16/27 > 13/36)


@pytest.mark.filterwarnings("ignore")  # sklearn warns on the n=1 degenerate input
def test_lw_identity_roundoff_edges():
    # eq-21's subtraction rounds around 0 here, or d2 is roundoff-scale
    # parity on the estimate always, on the intensity only where defined
    eps_band = 1e-12

    # n = 1: b2_bar = 0 exactly, so rho rounds to ~1e-16, as sklearn's does
    X1 = np.random.default_rng(14).standard_normal((1, 17))
    S_star, rho = lw_identity(X1)
    o = LedoitWolf(assume_centered=True).fit(X1)
    assert abs(rho) < eps_band and abs(rho - o.shrinkage_) < eps_band
    np.testing.assert_allclose(S_star, o.covariance_, rtol=1e-10, atol=1e-12)

    Xd = np.tile(np.random.default_rng(4).standard_normal((1, 8)), (5, 1))
    S_star, rho = lw_identity(Xd)
    o = LedoitWolf(assume_centered=True).fit(Xd)
    assert abs(rho) < eps_band and abs(rho - o.shrinkage_) < eps_band
    np.testing.assert_allclose(S_star, o.covariance_, rtol=1e-10, atol=1e-12)

    # p = 1: S = m*I trivially, so d2 = 0 -> rho = 0
    Xp1 = np.random.default_rng(7).standard_normal((30, 1))
    S_star, rho = lw_identity(Xp1)
    o = LedoitWolf(assume_centered=True).fit(Xp1)
    assert rho == 0.0 and o.shrinkage_ == 0.0
    np.testing.assert_allclose(S_star, o.covariance_, rtol=1e-12)

    # near-isotropic at an irrational scale: d2 ~ 1e-33 is noise, so the intensity is undefined
    # (sklearn gives 0 or 1 by scale factor); only the estimate, m*I to full precision, is asserted
    Xh = np.pi * np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
    S_star, _ = lw_identity(Xh)
    o = LedoitWolf(assume_centered=True).fit(Xh)
    # atol: they differ only on off-diagonal zeros
    np.testing.assert_allclose(S_star, np.pi**2 * np.eye(2), rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(S_star, o.covariance_, rtol=1e-14, atol=1e-15)


@pytest.mark.parametrize("n,p", SHAPES)
def test_lw_identity_conditioning(n, p):
    # strictly PD even where S is singular; eq-14 floor lambda_min >= rho*m
    rng = np.random.default_rng(30000 + n + 1000 * p)
    X = rng.standard_normal((n, p))
    S_star, rho = lw_identity(X)
    m = lw_scalars(X)["m"]
    assert 0.0 <= rho <= 1.0
    np.testing.assert_allclose(S_star, S_star.T, atol=1e-12)
    eigs = np.linalg.eigvalsh(S_star)
    # eigvalsh carries ~eps*lambda_max roundoff, which rtol alone cannot absorb
    assert eigs.min() >= rho * m - 64 * np.finfo(float).eps * max(eigs.max(), 1.0)
    assert eigs.min() > 0
    if p > n:
        assert eigs.max() / eigs.min() < 1e6


# ---------------------------------------------------------------------------
# T9: lw_const_corr (Ledoit & Wolf 2004, JPM, Appendices A and B) and oas (Chen et al. 2010, eq 23).
#
# Oracles: the vendored Wolf-lab reference (provenance in tests/reference/NOTICE.md) and a
# loop-form reimplementation of Appendix B. sklearn.covariance.oas is not an oracle for oas: it
# drops both 2/p terms and checks only the part the two share.
# ---------------------------------------------------------------------------


def _heterogeneous_correlation(n, p, seed):
    """Correlations that differ across pairs, so the constant-correlation target is wrong.

    Gives an interior intensity; under one factor with similar loadings delta clips to 1.
    """
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((p, p))
    Sigma = A @ A.T / p + np.eye(p) * 0.1
    return rng.multivariate_normal(np.zeros(p), Sigma, size=n)


def _covcor_reference(X):
    # k=0: no demeaning, so divisor n (A3, T9.4)
    import pandas as pd

    sys.path.insert(0, str(pathlib.Path(__file__).parent / "reference"))
    from covCor import covCor

    return np.asarray(covCor(pd.DataFrame(X), 0), dtype=float)


@pytest.mark.parametrize("n,p", SHAPES)
def test_const_corr_matches_the_vendored_reference(n, p):
    # T9.1: the authors' own code
    rng = np.random.default_rng(90000 + n + 1000 * p)
    X = rng.standard_normal((n, p)) @ np.diag(rng.uniform(0.5, 2.0, size=p))
    got, _ = lw_const_corr(X)
    np.testing.assert_allclose(got, _covcor_reference(X), rtol=1e-12, atol=1e-14)


def _const_corr_display_form(X):
    """Appendix B as printed: unordered-pair r̄, both ϑ̂ terms, the half, loops over t.

    Independent of the vectorization in three ways: no squared-data Gram matrix, the symmetric ρ̂,
    and r̄ over unordered pairs only.
    """
    n, p = X.shape
    S = X.T @ X / n
    sd = np.sqrt(np.diag(S))
    pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
    r_bar = sum(S[i, j] / (sd[i] * sd[j]) for i, j in pairs) / len(pairs)
    F = np.array([[S[i, i] if i == j else r_bar * sd[i] * sd[j] for j in range(p)] for i in range(p)])

    pi = np.array([[sum((X[t, i] * X[t, j] - S[i, j]) ** 2 for t in range(n)) / n
                    for j in range(p)] for i in range(p)])
    theta = np.array([[sum((X[t, i] ** 2 - S[i, i]) * (X[t, i] * X[t, j] - S[i, j])
                           for t in range(n)) / n for j in range(p)] for i in range(p)])

    gamma = sum((F[i, j] - S[i, j]) ** 2 for i in range(p) for j in range(p))
    rho = sum(pi[i, i] for i in range(p)) + sum(
        r_bar / 2 * (np.sqrt(S[j, j] / S[i, i]) * theta[i, j] + np.sqrt(S[i, i] / S[j, j]) * theta[j, i])
        for i, j in pairs for _ in (0, 1)  # each unordered pair appears twice in the ordered sum
    )
    delta = max(0.0, min((pi.sum() - rho) / gamma / n, 1.0))
    return delta * F + (1 - delta) * S, delta


@pytest.mark.parametrize("n,p", [(40, 6), (12, 9), (25, 4)])
def test_const_corr_matches_the_printed_display_form(n, p):
    # T9.1, and the asymmetric-rho identity of lw_const_corr's docstring
    X = _heterogeneous_correlation(n, p, 91000 + n + 1000 * p)
    got, delta = lw_const_corr(X)
    want, delta_want = _const_corr_display_form(X)
    assert 0.0 < delta < 1.0, "an interior intensity, else the clip hides an error"
    assert abs(delta - delta_want) < 1e-12
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize("n,p", SHAPES)
def test_const_corr_target_is_the_reference_targets_own_construction(n, p):
    # 9.11: the exported target, checked where the reference builds the same matrix
    X = _heterogeneous_correlation(n, p, 88000 + n + 1000 * p) if p > 1 else np.ones((n, 1))
    S = sample_cov(X)
    F, r_bar = const_corr_target(X)
    np.testing.assert_allclose(np.diag(F), np.diag(S), rtol=1e-14)
    if p > 1:
        sd = np.sqrt(np.diag(S))
        off = ~np.eye(p, dtype=bool)
        np.testing.assert_allclose(F[off], (r_bar * np.outer(sd, sd))[off], rtol=1e-13)
        # r_bar is the mean correlation over unordered pairs
        corr = S / np.outer(sd, sd)
        assert r_bar == pytest.approx(corr[np.triu_indices(p, 1)].mean(), rel=1e-12)


def test_patching_the_target_moves_the_estimator(monkeypatch):
    # 9.11: lw_const_corr must be built on const_corr_target
    X = _heterogeneous_correlation(40, 6, 89)
    base, _ = lw_const_corr(X)

    real = estimators.const_corr_target

    def shifted(Z):
        F, r_bar = real(Z)
        F = F.copy()
        off = ~np.eye(F.shape[0], dtype=bool)
        F[off] *= 1.5
        return F, r_bar

    monkeypatch.setattr(estimators, "const_corr_target", shifted)
    moved, _ = lw_const_corr(X)
    assert np.abs(moved - base).max() > 1e-6, "the estimator does not read the exported target"


def test_const_corr_target_refuses_a_zero_variance_column():
    X = np.random.default_rng(90).standard_normal((20, 4))
    X[:, 1] = 0.0
    with pytest.raises(ValueError, match="zero or negative sample variance"):
        const_corr_target(X)


def test_const_corr_hand_computed_3x3_exact_rationals():
    # T9.1 hand fixture, exact because equal variances make every sd ratio 1. Columns are
    # cyclic shifts of (2,1,-1,-2,0,0), so each has sum of squares 10 and s_ii = 10/6 = 5/3:
    #   s12 = 1/2, s13 = -2/3, s23 = 1/2       r_ij = (3/5)s_ij = 3/10, -2/5, 3/10
    #   r_bar = (3/10 - 4/10 + 3/10)/3 = 1/15  f_ij = r_bar * 5/3 = 1/9 off the diagonal
    #   gamma = 49/27, pi = 139/9, rho = 1184/135, kappa = 901/245, delta = kappa/6 = 901/1470
    X = np.array([[2, 1, -1], [1, -1, -2], [-1, -2, 0], [-2, 0, 0], [0, 0, 2], [0, 2, 1]], dtype=float)
    got, delta = lw_const_corr(X)
    assert delta == pytest.approx(901 / 1470, rel=1e-14)
    off_12, off_13 = 989 / 3780, -359 / 1890
    want = np.array([[5 / 3, off_12, off_13], [off_12, 5 / 3, off_12], [off_13, off_12, 5 / 3]])
    np.testing.assert_allclose(got, want, rtol=1e-14, atol=1e-15)


@pytest.mark.parametrize("n,p", SHAPES)
def test_const_corr_differs_from_identity_target(n, p):
    # T9.2: confusing the two 2004 papers
    rng = np.random.default_rng(92000 + n + 1000 * p)
    X = rng.standard_normal((n, p)) @ np.diag(rng.uniform(0.5, 2.0, size=p))
    cc, _ = lw_const_corr(X)
    ident, _ = lw_identity(X)
    if p > 1:
        assert np.abs(cc - ident).max() > 0.05 * np.abs(sample_cov(X)).max()


def test_the_two_targets_differ_structurally_not_just_numerically():
    # T9.2: identity moves the diagonal, constant correlation never does
    # scaling columns leaves every correlation alone, so delta stays interior
    X = _heterogeneous_correlation(40, 8, 93) @ np.diag([0.2, 0.4, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0])
    S = sample_cov(X)
    cc, delta = lw_const_corr(X)
    ident, rho = lw_identity(X)
    assert 0.0 < delta < 1.0 and 0.0 < rho < 1.0
    np.testing.assert_allclose(np.diag(cc), np.diag(S), rtol=1e-13)
    # relative: the absolute move tracks the variance
    moved = np.abs(np.diag(ident) - np.diag(S)) / np.diag(S)
    assert moved.max() > 0.1, f"identity shrinkage must move the diagonal, moved {moved.max():.3f}"


@pytest.mark.parametrize("n,p", SHAPES)
def test_const_corr_keeps_the_estimator_contract(n, p):
    # T9.4: divisor n, no centring of its own
    rng = np.random.default_rng(94000 + n + 1000 * p)
    X = rng.standard_normal((n, p)) + 7.0  # a large mean; centring would show at once
    S = sample_cov(X)
    got, delta = lw_const_corr(X)
    np.testing.assert_allclose(np.diag(got), np.diag(S), rtol=1e-13)
    implied_F = (got - (1 - delta) * S) / delta if delta > 0 else None
    if implied_F is not None:
        np.testing.assert_allclose(np.diag(implied_F), np.diag(S), rtol=1e-9)


def test_const_corr_is_positive_definite_where_the_sample_covariance_is_singular():
    rng = np.random.default_rng(95)
    f = rng.standard_normal((30, 1))
    X = f @ np.ones((1, 60)) * 0.6 + rng.standard_normal((30, 60)) * 0.8
    S = sample_cov(X)
    got, _ = lw_const_corr(X)
    assert np.linalg.eigvalsh(S).min() < 1e-12
    assert np.linalg.eigvalsh(got).min() > 1e-3


def test_const_corr_degenerate_inputs():
    # T9.5
    rng = np.random.default_rng(96)

    # identical columns: F = S exactly, so gamma = 0; seed-dependent, 387 of 500 seeds (TARGETS.md
    # section 7), since bitwise agreement rides on the rounding of r_bar*sqrt(s_ii s_jj)
    X = np.tile(rng.standard_normal((30, 1)), (1, 4))
    got, delta = lw_const_corr(X)
    assert delta == 0.0
    np.testing.assert_allclose(got, sample_cov(X), rtol=0, atol=0)

    # p = 1: no pairs, so r_bar is undefined
    X1 = rng.standard_normal((30, 1))
    got, delta = lw_const_corr(X1)
    assert delta == 0.0
    np.testing.assert_allclose(got, sample_cov(X1), rtol=0, atol=0)

    # p = 2: gamma is ~1e-33, not 0, so the clip fires and not the guard. Also seed-dependent,
    # 454 of 500 draws (TARGETS.md section 7); the guard fires on the other 46 and returns 0.0
    X2 = rng.standard_normal((30, 2))
    got, delta = lw_const_corr(X2)
    assert delta == 1.0
    np.testing.assert_allclose(got, sample_cov(X2), rtol=1e-14, atol=1e-15)

    # n = 1 is admissible: rank one, variances still positive
    Xone = rng.standard_normal((1, 5))
    got, delta = lw_const_corr(Xone)
    np.testing.assert_allclose(np.diag(got), np.diag(sample_cov(Xone)), rtol=1e-13)

    # zero variance, so no correlation exists: raises
    Xbad = rng.standard_normal((20, 4))
    Xbad[:, 2] = 0.0
    with pytest.raises(ValueError, match="zero or negative sample variance"):
        lw_const_corr(Xbad)


def test_oas_hand_computed_and_sklearns_variant_provably_differs():
    # T9.3 hand fixture. Columns (1,1,1,1), (1,-1,1,-1), 2*(1,1,-1,-1) tiled three times are
    # orthogonal, so S = diag(1, 1, 4) exactly at n = 12, p = 3:
    #   tr = 6,  Tr(S^2) = 18,  tr^2/p = 12
    #   eq 23:   num = (1 - 2/3)*18 + 36 = 42,  den = (12 + 1 - 2/3)*6 = 74,  rho = 21/37
    #   sklearn: num = 18 + 36 = 54,            den = 13*6 = 78,              rho = 9/13
    # 0.125 apart at p = 3, both interior, so the clip hides neither.
    block = np.array([[1, 1, 2], [1, -1, 2], [1, 1, -2], [1, -1, -2]], dtype=float)
    X = np.tile(block, (3, 1))
    assert np.array_equal(sample_cov(X), np.diag([1.0, 1.0, 4.0]))

    got, rho = oas(X)
    assert rho == pytest.approx(21 / 37, rel=1e-14)
    np.testing.assert_allclose(np.diag(got), [58 / 37, 58 / 37, 106 / 37], rtol=1e-14)
    np.testing.assert_allclose(got, np.diag(np.diag(got)), atol=1e-15)

    _, rho_sk = sk_oas(X, assume_centered=True)
    assert rho_sk == pytest.approx(9 / 13, rel=1e-14)
    assert abs(rho - rho_sk) > 0.12, "if these ever agree at p = 3, one of the two formulas moved"


@pytest.mark.parametrize("n,p", [(120, 3), (200, 5), (400, 10), (1200, 30), (4000, 100)])
def test_oas_differs_from_sklearn_only_by_the_documented_2_over_p_terms(n, p):
    # T9.3: reinstating sklearn's omission must reproduce sklearn exactly
    rng = np.random.default_rng(97000 + n + 1000 * p)
    A = rng.standard_normal((p, p))
    Sigma = A @ A.T / p + np.eye(p) * 0.2
    X = rng.multivariate_normal(np.zeros(p), Sigma, size=n)

    S = sample_cov(X)
    tr, tr_sq = np.trace(S), np.sum(S * S)
    as_sklearn = min((tr_sq + tr**2) / ((n + 1) * (tr_sq - tr**2 / p)), 1.0)

    _, rho = oas(X)
    _, rho_sk = sk_oas(X, assume_centered=True)
    assert rho_sk == pytest.approx(as_sklearn, rel=1e-12)
    assert 0.0 < rho < 1.0 and 0.0 < rho_sk < 1.0
    # eq 23 is the smaller: 2/p cuts the numerator, raises the denominator
    assert rho < rho_sk
    assert abs(rho - rho_sk) < 0.05 / p  # the gap is O(1/p): 1.3e-2 at p=3, 1.2e-5 at p=100


def test_oas_shrinks_toward_sklearns_variant_as_p_grows():
    # T9.3: sklearn is eq 23's p -> infinity limit
    rng = np.random.default_rng(98)
    gaps = []
    for p in (5, 20, 80):
        X = rng.standard_normal((40 * p, p)) @ np.diag(rng.uniform(0.5, 2.0, size=p))
        _, rho = oas(X)
        _, rho_sk = sk_oas(X, assume_centered=True)
        gaps.append(abs(rho - rho_sk))
    assert gaps[0] > gaps[1] > gaps[2]


@pytest.mark.parametrize("n,p", SHAPES)
def test_oas_keeps_the_estimator_contract_and_stays_positive_definite(n, p):
    # T9.4: exactly (1-rho)S + rho*(tr(S)/p)I, and PD
    rng = np.random.default_rng(99000 + n + 1000 * p)
    X = rng.standard_normal((n, p)) + 7.0
    S = sample_cov(X)
    got, rho = oas(X)
    assert 0.0 <= rho <= 1.0
    want = (1 - rho) * S + rho * (np.trace(S) / p) * np.eye(p)
    np.testing.assert_allclose(got, want, rtol=1e-13, atol=1e-14)
    assert np.linalg.eigvalsh(got).min() > 0


def test_oas_degenerate_inputs():
    # T9.5
    # S = I exactly, so F = S and rho is immaterial
    X = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
    got, rho = oas(X)
    assert rho == 1.0
    np.testing.assert_allclose(got, np.eye(2), atol=1e-15)
    _, rho_sk = sk_oas(X, assume_centered=True)
    assert rho_sk == 1.0

    # p = 1: the denominator vanishes for every input
    X1 = np.random.default_rng(100).standard_normal((30, 1))
    got, rho = oas(X1)
    assert rho == 1.0
    np.testing.assert_allclose(got, sample_cov(X1), rtol=1e-14)

    # n = 1: rank one, and the clip binds
    Xone = np.random.default_rng(101).standard_normal((1, 6))
    got, rho = oas(Xone)
    assert rho == 1.0
    np.testing.assert_allclose(got, np.trace(sample_cov(Xone)) / 6 * np.eye(6), atol=1e-14)

    # zero variance is fine here, the target needs only the trace
    Xz = np.random.default_rng(102).standard_normal((20, 4))
    Xz[:, 1] = 0.0
    got, rho = oas(Xz)
    assert 0.0 < rho <= 1.0
    assert np.linalg.eigvalsh(got).min() > 0
