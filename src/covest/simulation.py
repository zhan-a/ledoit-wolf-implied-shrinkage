"""JMVA Section 4.2 Monte Carlo: norm/loss/PRIAL definitions, DGP, and the analytic anchor.

The pure formulas are the paper's: norm and loss from Section 2 and Definition 1 (p. 367, 376),
PRIAL from the Section 4 introduction (p. 382-383), the analytic curve from Section 4.2. The DGP
(draw_covariance) and the replication harness (replicate / run_replications / simulate_grid)
implement Section 4.2; TARGETS.md T2/T3 give the grids and TARGETS.md A1 the eigenvalue-draw
convention.
"""

from collections.abc import Sequence

import numpy as np
from scipy.optimize import brentq

from covest.estimators import lw_identity, sample_cov


# <A, B> = tr(A B') / p  (paper Section 2.1, p. 368; Definition 1, p. 376)
def inner(A: np.ndarray, B: np.ndarray) -> float:
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    p = A.shape[0]
    return float(np.trace(A @ B.T) / p)


def norm_sq(A: np.ndarray) -> float:
    """||A||^2 = tr(A A') / p, the (1/p)-normalized squared Frobenius norm; identity has norm 1.

    Non-standard: dropping the 1/p, like a divisor n - 1 in S, level-shifts every risk.
    """
    return inner(A, A)


def loss(Sigma_hat: np.ndarray, Sigma: np.ndarray) -> float:
    return norm_sq(np.asarray(Sigma_hat, dtype=float) - np.asarray(Sigma, dtype=float))


def prial(losses_sample: np.ndarray, losses_estimator: np.ndarray) -> float:
    """PRIAL in percent: (E||S-Sig||^2 - E||Shat-Sig||^2) / E||S-Sig||^2 * 100.

    Expectations are replication averages. PRIAL(S) = 0 by definition; PRIAL <= 100.
    """
    ls = float(np.mean(losses_sample))
    le = float(np.mean(losses_estimator))
    return (ls - le) / ls * 100.0


def analytic_prial(p_over_n: float, alpha2: float) -> float:
    """The paper's asymptotic PRIAL 'speed of light' (section 4.2): (p/n)/(p/n + alpha^2) * 100.

    Simulated PRIAL must converge to this as p*n grows.
    """
    return p_over_n / (p_over_n + alpha2) * 100.0


def _match_realized_moments(p, alpha2, rng):
    """Log-normal eigenvalues rescaled so the realized mu and dispersion are exact.

    lam_i = exp(m + s z_i) with two constraints, using ||A||^2 = tr(AA')/p:

        (1/p) sum lam_i       = 1        -> mu = 1
        (1/p) sum (lam_i - 1)^2 = alpha2 -> ||Sigma - mu I||^2 = alpha2

    The second reduces to (1/p) sum lam_i^2 = 1 + alpha2 given the first, so with
    G1(s) = mean(e^{s z}) and G2(s) = mean(e^{2 s z}) the constraints become e^m = 1/G1(s)
    and G2(s)/G1(s)^2 = 1 + alpha2. Solved in log space, so every eigenvalue stays positive.
    An affine shift-and-scale hits the same moments but drives ~17% of draws negative at
    p = 20, alpha2 = 1/2.

    Feasible only for alpha2 < p - 1: the matched ratio mean(lam^2) / mean(lam)^2 is below p for
    any p positive eigenvalues, so a larger alpha2 has no root. The grids (alpha2 = 1/2, p >= 3) are
    far inside.
    """
    if p == 1:
        return np.ones(1)
    if alpha2 >= p - 1:
        raise ValueError(
            f"alpha2 = {alpha2} is not attainable at p = {p}: the realized dispersion of p positive "
            f"eigenvalues with mean 1 is below p - 1 = {p - 1}"
        )
    z = rng.standard_normal(p)
    z = z - z.mean()
    if not np.any(z):
        return np.ones(p)

    def excess(s):
        return np.mean(np.exp(2.0 * s * z)) / np.mean(np.exp(s * z)) ** 2 - (1.0 + alpha2)

    hi = 0.1
    while excess(hi) < 0.0:
        hi *= 2.0
    s = brentq(excess, 1e-12, hi, xtol=1e-15, rtol=8.9e-16)
    lam = np.exp(s * z)
    return lam / lam.mean()


def draw_covariance(
    p: int, alpha2: float, rng: np.random.Generator, convention: str = "realized"
) -> np.ndarray:
    """Draw diagonal Sigma with log-normal eigenvalues, grand mean 1 and dispersion alpha2.

    Sigma is diagonal without loss of generality (paper section 4.2): the loss, the
    estimator and the identity target are all orthogonally equivariant.

    convention="realized" (default) follows the paper's definition of alpha2 on p.368,
    alpha^2 = ||Sigma - mu I||^2, a functional of the realized Sigma. Section 4.2 calls it "the
    cross-sectional dispersion of population eigenvalues", set to 1/2, without saying how the draw
    achieves it (TARGETS.md A1). Both mu and alpha2 are exact per replication.

    convention="population" takes alpha2 as the log-normal's population variance, so the realized
    dispersion fluctuates around it (sd 0.50 at p=20, alpha2=1/2). It inflates PRIAL to ~53.9%
    against the paper's 49.3%; not for reproduction runs (TARGETS.md A1).
    """
    if convention == "realized":
        return np.diag(_match_realized_moments(p, alpha2, rng))
    if convention == "population":
        sigma2_log = np.log1p(alpha2)
        return np.diag(rng.lognormal(-sigma2_log / 2.0, np.sqrt(sigma2_log), size=p))
    raise ValueError(f"unknown convention {convention!r}; use 'realized' or 'population'")


def replicate(
    p: int, n: int, alpha2: float, rng: np.random.Generator, convention: str = "realized"
) -> tuple[float, float, float]:
    """One Monte-Carlo replication: draw Sigma, draw X, return (loss_S, loss_S*, rho).

    X is n x p (code orientation) with iid N(0, Sigma) rows, mean known zero, matching the
    divisor-n, no-centering convention of sample_cov.
    """
    Sigma = draw_covariance(p, alpha2, rng, convention=convention)
    X = rng.standard_normal((n, p)) * np.sqrt(np.diag(Sigma))
    S = sample_cov(X)
    S_star, rho = lw_identity(X)
    return loss(S, Sigma), loss(S_star, Sigma), rho


# seeded per point, so independent of run order
def run_replications(
    p: int,
    n: int,
    alpha2: float = 0.5,
    n_reps: int = 1000,
    seed: int = 20040,
    convention: str = "realized",
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng([seed, p, n])
    losses_s = np.empty(n_reps)
    losses_star = np.empty(n_reps)
    rhos = np.empty(n_reps)
    for r in range(n_reps):
        losses_s[r], losses_star[r], rhos[r] = replicate(p, n, alpha2, rng, convention)
    return {"losses_sample": losses_s, "losses_shrunk": losses_star, "rho": rhos}


def prial_stderr(losses_sample: np.ndarray, losses_estimator: np.ndarray) -> float:
    """Monte-Carlo standard error of the PRIAL, in percentage points.

    PRIAL = (1 - R) * 100 with R = mean(l_e)/mean(l_s), a ratio of means over the same
    replications; the two losses are strongly positively correlated (same Sigma, same X). Delta
    method:

        Var(R) ~= (1/N) * (1/mean(l_s)^2) * [Var(l_e) - 2 R Cov(l_e, l_s) + R^2 Var(l_s)]

    Without the covariance term the error bar is substantially overstated.
    """
    le = np.asarray(losses_estimator, dtype=float)
    ls = np.asarray(losses_sample, dtype=float)
    N = ls.size
    ls_bar = float(np.mean(ls))
    R = float(np.mean(le)) / ls_bar
    cov = np.cov(le, ls, ddof=1)
    var_R = (cov[0, 0] - 2.0 * R * cov[0, 1] + R**2 * cov[1, 1]) / (N * ls_bar**2)
    return 100.0 * float(np.sqrt(max(var_R, 0.0)))


def simulate_grid(
    grid: Sequence[tuple[int, int]],
    alpha2: float = 0.5,
    n_reps: int = 1000,
    seed: int = 20040,
    convention: str = "realized",
) -> list[dict[str, float]]:
    """1000-replication loss grids for TARGETS.md T1/T2/T3 (seeded).

    grid is a sequence of (p, n) design points. Returns one record per point: the risks
    (average losses) of S and S*, their Monte-Carlo standard errors, the simulated PRIAL with
    its standard error, and the analytic asymptotic PRIAL at that point for comparison.
    """
    records = []
    for p, n in grid:
        rep = run_replications(p, n, alpha2, n_reps, seed, convention)
        ls, le = rep["losses_sample"], rep["losses_shrunk"]
        records.append(
            {
                "p": p,
                "n": n,
                "p_times_n": p * n,
                "p_over_n": p / n,
                "risk_sample": float(np.mean(ls)),
                "se_risk_sample": float(np.std(ls, ddof=1) / np.sqrt(ls.size)),
                "risk_shrunk": float(np.mean(le)),
                "se_risk_shrunk": float(np.std(le, ddof=1) / np.sqrt(le.size)),
                "prial": prial(ls, le),
                "se_prial": prial_stderr(ls, le),
                "analytic_prial": analytic_prial(p / n, alpha2),
                "mean_rho": float(np.mean(rep["rho"])),
            }
        )
    return records


def condition_number(A: np.ndarray) -> float:
    w = np.linalg.eigvalsh(A)
    return float(w[-1] / w[0])


def replicate_conditioning(
    p: int, n: int, alpha2: float, rng: np.random.Generator, convention: str = "realized"
) -> tuple[float, float, float]:
    """One section-4.4 replication: condition numbers of (Sigma, S, S*).

    kappa(S) is nan unless p < n (TARGETS.md A2). For p > n, S has rank at most n, so it is
    singular and any finite value would be eigvalsh roundoff.
    """
    Sigma = draw_covariance(p, alpha2, rng, convention=convention)
    lam = np.diag(Sigma)
    X = rng.standard_normal((n, p)) * np.sqrt(lam)
    kappa_sample = condition_number(sample_cov(X)) if p < n else np.nan
    S_star, _ = lw_identity(X)
    return float(lam.max() / lam.min()), kappa_sample, condition_number(S_star)


def simulate_condition_grid(
    grid: Sequence[tuple[int, int]],
    alpha2: float = 0.5,
    n_reps: int = 1000,
    seed: int = 20040,
    convention: str = "realized",
) -> list[dict[str, float]]:
    """Condition numbers of Sigma, S and S* per (p, n) point: Figure 9, TARGETS.md T3.

    kappa_* is the mean, the paper's statistic for S and S* (p. 387); Sigma is averaged too,
    since a fresh Sigma is drawn every replication. Median and max are diagnostics only.
    """
    records = []
    for p, n in grid:
        rng = np.random.default_rng([seed, p, n])
        k = np.array([replicate_conditioning(p, n, alpha2, rng, convention) for _ in range(n_reps)])
        rec = {"p": p, "n": n, "p_over_n": p / n}
        for j, name in enumerate(("sigma", "sample", "shrunk")):
            col = k[:, j]
            rec[f"kappa_{name}"] = float(np.mean(col))
            rec[f"se_kappa_{name}"] = float(np.std(col, ddof=1) / np.sqrt(n_reps))
            rec[f"median_kappa_{name}"] = float(np.median(col))
            rec[f"max_kappa_{name}"] = float(np.max(col))
        records.append(rec)
    return records
