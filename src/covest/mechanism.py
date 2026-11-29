"""The constraint's coefficient asset by asset (TARGETS.md section 10, report/algebra.md section 3).

One rebalance per call: g = (S - T)1 over the p assets of the window, the stored lambda, and
||D||^2 under the 1/p-normalised inner product of report/algebra.md section 1.

Sums use np.sum(x * y): a BLAS dot rounds differently across platforms, and CI recomputes these
columns from the stored files to 1e-12 relative, near-zero sums included.
"""

import numpy as np


# g = (S - T)1, so D1 = -g for D = T - S (report/algebra.md section 3)
def row_sums(S, T) -> np.ndarray:
    return np.sum(np.asarray(S, dtype=float) - np.asarray(T, dtype=float), axis=1)


# c_i = 2 lam_i g_i / (p ||D||^2), summing to rho_constraint (report/algebra.md section 3)
def contributions(lam, g, d2) -> np.ndarray:
    lam = np.asarray(lam, dtype=float)
    g = np.asarray(g, dtype=float)
    return 2.0 * lam * g / (g.size * d2)


# Sum of the contributions, section 2's closed form asset by asset (report/algebra.md section 3)
def rho_constraint_sum(lam, g, d2) -> float:
    return float(np.sum(contributions(lam, g, d2)))


# 2 lam_bar g_bar / ||D||^2, the coefficient of -2 lam_bar 11' (report/algebra.md section 3)
def rho_level(lam, g, d2) -> float:
    g = np.asarray(g, dtype=float)
    p = g.size
    return float(2.0 * (np.sum(np.asarray(lam, dtype=float)) / p) * (np.sum(g) / p) / d2)


# The remainder's coefficient, fixed under any c 11' added to S_tilde (report/algebra.md section 3)
def rho_shape(lam, g, d2) -> float:
    # by difference: src centres nothing outside the engine (T7.3)
    return rho_constraint_sum(lam, g, d2) - rho_level(lam, g, d2)


# Total contribution of the held assets, the solver's residue on lambda (TARGETS.md section 10)
def rho_held(c, active) -> float:
    return float(np.sum(np.asarray(c, dtype=float)[~np.asarray(active, dtype=bool)]))


# The active contributions, or None when every one is exactly zero (A empty included)
def _active_part(c, active):
    part = np.asarray(c, dtype=float)[np.asarray(active, dtype=bool)]
    return part if np.any(part != 0.0) else None


# |sum_A c_i| / sum_A |c_i|: 1 when the active c_i share one sign (report/algebra.md section 3)
def concordance(c, active) -> float:
    part = _active_part(c, active)
    if part is None:
        return float("nan")
    return float(np.abs(np.sum(part)) / np.sum(np.abs(part)))


# (sum_A |c_i|)^2 / sum_A c_i^2, equal contributions as concentrated (report/algebra.md section 3)
def n_effective(c, active) -> float:
    part = _active_part(c, active)
    if part is None:
        return float("nan")
    return float(np.sum(np.abs(part)) ** 2 / np.sum(part * part))


# ||P_V(D)||^2 / ||D||^2 = 2 (g'g - (1'g)^2 / (2p)) / (p^2 ||D||^2) (report/algebra.md section 3)
def share_v(g, d2) -> float:
    g = np.asarray(g, dtype=float)
    p = g.size
    total = np.sum(g)
    return float(2.0 * (np.sum(g * g) - total * total / (2 * p)) / (p * p * d2))


# u = (1'g)^2 / (p^3 ||D||^2), the share of ||D||^2 along 11' (report/algebra.md section 3)
def uniform_share(g, d2) -> float:
    g = np.asarray(g, dtype=float)
    p = g.size
    total = np.sum(g)
    return float(total * total / (p**3 * d2))


# P_V(D) = a1' + 1a' with a_k = [(D1)_k - 1'D1/(2p)] / p (report/algebra.md section 3)
def projection_v(D) -> np.ndarray:
    D = np.asarray(D, dtype=float)
    p = D.shape[0]
    r = np.sum(D, axis=1)
    a = (r - np.sum(r) / (2 * p)) / p
    return np.add.outer(a, a)


# cos(Delta, P_V(D)), Delta = -(lam 1' + 1 lam'); nan for a zero move (report/algebra.md section 3)
def aim(lam, g, d2) -> float:
    lam = np.asarray(lam, dtype=float)
    g = np.asarray(g, dtype=float)
    p = g.size
    total = np.sum(lam)
    move = np.sqrt(2.0 * np.sum(lam * lam) + 2.0 * total * total / p)
    denominator = move * np.sqrt(share_v(g, d2) * d2)
    if denominator == 0.0:
        return float("nan")
    return float((2.0 * np.sum(lam * g) / p) / denominator)
