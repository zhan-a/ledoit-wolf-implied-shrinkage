"""Data orientation: X has shape (n, p): n observations in rows, p variables in columns (sklearn
convention). The paper's X is the transpose (p x n); formulas are adapted accordingly.

Each estimator returns (Sigma_hat, intensity), the intensity being the shrinkage weight on the
target (0.0 for the sample covariance).
"""

import numpy as np


def sample_cov(X: np.ndarray) -> np.ndarray:
    """Sample covariance S = X'X / n  (Ledoit & Wolf 2004, Sections 2 and 3.2, p. 367, 377).

    The paper assumes known mean zero, so there is no centring and the divisor is n. Simulation
    data is generated mean-zero. On real returns the portfolio engine demeans each 120-month window
    once, in one named function, before calling this (TARGETS.md section 8, C1); no estimator
    centres.
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    return X.T @ X / n


def lw_scalars(X: np.ndarray) -> dict[str, float]:
    """The five sample scalars of Ledoit & Wolf (2004), Section 3.3 (Lemmas 3.2-3.5, p. 379-380).

        m      = tr(S)/p                                   (Lemma 3.2)
        d2     = ||S - m I||^2                             (Lemma 3.3; norm tr(AA')/p)
        b2_bar = (1/n^2) sum_k ||x_k x_k' - S||^2          (Lemma 3.4, via the eq-21 fast form)
        b2     = min(b2_bar, d2)                           (Lemma 3.4 clip, so a2 >= 0)
        a2     = d2 - b2                                   (Lemma 3.5)

    b2_bar uses the eq-21 display form (p. 384) in the code's n x p orientation. A separate function
    because the extension (TARGETS.md T8) compares intensities.

    Roundoff edge: b2_bar is >= 0 by definition (Lemma 3.4 is a sum of squared norms), but the
    eq-21 subtraction can round to ~-1e-16 when the true value is 0 (n = 1, exactly duplicated
    observations). Unclamped, for exact parity with the sklearn oracle, which returns the same tiny
    negative; unreachable on every target grid (min b2_bar there ~2e-3).
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    S = X.T @ X / n
    m = np.trace(S) / p
    d2 = np.sum((S - m * np.eye(p)) ** 2) / p
    X2 = X**2
    b2_bar = np.sum(X2.T @ X2 / n) / (p * n) - np.sum(S**2) / (p * n)
    b2 = min(b2_bar, d2)
    a2 = d2 - b2
    return {"m": m, "d2": d2, "b2_bar": b2_bar, "b2": b2, "a2": a2}


def lw_identity(X: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf shrinkage to (scaled) identity, eq (14) of the paper (Section 3.3, p. 380).

        m  = tr(S)/p
        d2 = ||S - m I||^2                      (norm: tr(AA')/p)
        b2_bar = (1/n^2) sum_k ||x_k x_k' - S||^2   (fast form: eq 21)
        b2 = min(b2_bar, d2)
        a2 = d2 - b2
        S* = (b2/d2) m I + (a2/d2) S            intensity rho = b2/d2

    Returns (S_star, rho). TARGETS.md T4 oracle: sklearn.covariance.LedoitWolf
    (assume_centered=True), at rtol 1e-8 and atol 1e-10 on the estimate and 1e-10 on the intensity.

    d2 = 0 means S is exactly m*I; every rho then yields the same matrix, so (S, 0.0) is returned,
    sklearn's shrinkage=0 convention.
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    S = X.T @ X / n
    sc = lw_scalars(X)
    if sc["d2"] == 0.0:
        return S, 0.0
    rho = sc["b2"] / sc["d2"]
    S_star = (sc["b2"] / sc["d2"]) * sc["m"] * np.eye(p) + (sc["a2"] / sc["d2"]) * S
    return S_star, rho


def const_corr_target(X: np.ndarray) -> tuple[np.ndarray, float]:
    """The constant-correlation target F and the average correlation r̄ (Ledoit & Wolf 2004, JPM).

        r̄    = average off-diagonal sample correlation
        f_ii = s_ii,   f_ij = r̄ √(s_ii s_jj)                      (Appendix A eq 3)

    Shared by the extension and `lw_const_corr`, so both use one target (TARGETS.md 9.10, 9.11).
    Raises on a non-positive sample variance, where no correlation exists. At p = 1 there are no
    pairs, so r̄ is nan and F = S.
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    S = X.T @ X / n
    var = np.diag(S).copy()
    if np.any(var <= 0.0):
        bad = np.flatnonzero(var <= 0.0)[:3].tolist()
        raise ValueError(
            f"zero or negative sample variance in columns {bad}; the constant-correlation "
            "target is undefined there. Admit columns on positive variance first (C3)."
        )
    if p < 2:
        return S.copy(), float("nan")
    outer_sd = np.outer(np.sqrt(var), np.sqrt(var))
    r_bar = float((np.sum(S / outer_sd) - p) / (p * (p - 1)))
    F = r_bar * outer_sd
    np.fill_diagonal(F, var)
    return F, r_bar


def lw_const_corr(X: np.ndarray) -> tuple[np.ndarray, float]:
    """Constant-correlation-target shrinkage, "Honey, I Shrunk the Sample Covariance Matrix"
    (JPM 30(4), 110-119, 2004), Appendices A and B. Not the JMVA estimator above.

        r̄    = average off-diagonal sample correlation
        F    = r̄ √(s_ii s_jj) off the diagonal, s_ii on it       (Appendix A eq 3)
        κ̂    = (π̂ − ρ̂) / γ̂                                       (Appendix B)
        δ̂*   = max{0, min{κ̂/n, 1}}                               (eq 5)
        Σ̂    = δ̂* F + (1 − δ̂*) S

    Two identities remove the loop over t. π̂_ij = (1/n) Σ_t x_ti² x_tj² − s_ij², one Gram matrix
    of the squared data, and ϑ̂_ii,ij = (1/n) Σ_t x_ti³ x_tj − s_ii s_ij. ρ̂'s off-diagonal part is
    taken asymmetrically, r̄ Σ_{i≠j} √(s_jj/s_ii) ϑ̂_ii,ij, without the ½ and the second ϑ̂ term:
    exact, since relabelling (i, j) → (j, i) in that term and using ϑ̂_ii,ij = ϑ̂_ii,ji turns it
    into the first, so the half cancels.

    Returns (Sigma_hat, delta_star). No sklearn oracle exists, so T9.1 checks this against the
    Wolf-lab covShrinkage reference in tests/reference plus a hand-computed fixture, and T9.2
    asserts it differs from lw_identity on the same input.

    γ̂ = 0 means S equals F, so every δ̂* gives the same matrix; returns (S, 0.0) as lw_identity
    does when d2 = 0. Identical columns reach it in 387 of 500 seeds: F's off-diagonal is
    r̄·√(s_ii s_jj), so bitwise agreement with s_ij depends on the rounding of that product, and a
    test of it must fix the seed.

    Roundoff edge: at p = 2 the target equals S for any data, r̄ being the single sample
    correlation, so γ̂ is zero in exact arithmetic but usually not in floating point, since r̄ sums
    S/√(s_ii s_jj) over ordered pairs including the diagonal, whose entries are 1 only to roundoff.
    The branch depends on the draw: over 500 seeds at n = 30, δ̂* is 1 (γ̂ ~1e-33, κ̂/n past the
    clip) in 454 cases and 0.0 (the guard on an exact zero) in 46. Either way Σ̂ is S to ~2e-16, so
    only the reported intensity differs, meaningless at p = 2. No tolerance: the reference behaves
    the same, C3 admits nothing below P_MIN = 3, and a tolerance would break exact parity with it.
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    S = X.T @ X / n
    var = np.diag(S).copy()
    F, r_bar = const_corr_target(X)  # raises on non-positive variance; 9.11's one target
    if p < 2:
        return S, 0.0
    sd = np.sqrt(var)

    gamma = float(np.sum((F - S) ** 2))
    if gamma == 0.0:
        return S, 0.0

    X2 = X**2
    pi_mat = X2.T @ X2 / n - S**2  # π̂_ij, by the first identity above
    pi_hat = float(pi_mat.sum())

    theta = (X**3).T @ X / n - var[:, None] * S  # ϑ̂_ii,ij, rows indexed by i
    np.fill_diagonal(theta, 0.0)
    # the asymmetric form above, halves cancelled
    rho_hat = float(np.trace(pi_mat) + r_bar * np.sum((sd[None, :] / sd[:, None]) * theta))

    delta = max(0.0, min((pi_hat - rho_hat) / gamma / n, 1.0))
    return delta * F + (1.0 - delta) * S, delta


def oas(X: np.ndarray) -> tuple[np.ndarray, float]:
    """Oracle Approximating Shrinkage, Chen-Wiesel-Eldar-Hero (2010), IEEE TSP 58(10), 5016-5029.

        Ŝ  = (1/n) Σ_i x_i x_iᵗ                                      (eq 2)
        F̂  = (Tr(Ŝ)/p) I                                            (eq 3)
        ρ̂  = min{ [(1−2/p)Tr(Ŝ²) + Tr²(Ŝ)]
                  / [(n+1−2/p)(Tr(Ŝ²) − Tr²(Ŝ)/p)], 1 }              (eq 23)
        Σ̂  = (1 − ρ̂) Ŝ + ρ̂ F̂                                        (eq 4)

    Tr²(Ŝ) is (Tr Ŝ)², not Tr(Ŝ²). Eq (2) divides by n and does not centre, as every estimator
    here.

    Returns (Sigma_hat, rho), by the published eq (23) with both occurrences of 2/p.
    sklearn.covariance.oas drops them and so computes the p → ∞ limit; it checks the O(1) part
    only and is no oracle for this function (T9.3).

    The denominator vanishes exactly when Ŝ = m I, where F̂ = Ŝ and ρ̂ is immaterial; returns
    ρ̂ = 1 there. The guard is `den <= 0.0`, so a denominator that roundoff drives slightly negative
    takes the same branch; sklearn's is `den == 0`. At p = 1 sklearn returns 0.0 and eq (23) is
    0/0, so neither supports 1; both give Σ̂ = Ŝ, and only the reported intensity differs.
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    S = X.T @ X / n
    tr = float(np.trace(S))
    tr_sq = float(np.sum(S * S))  # Tr(S²), S symmetric
    num = (1.0 - 2.0 / p) * tr_sq + tr**2
    den = (n + 1.0 - 2.0 / p) * (tr_sq - tr**2 / p)
    rho = 1.0 if den <= 0.0 else min(num / den, 1.0)
    return (1.0 - rho) * S + rho * (tr / p) * np.eye(p), rho
