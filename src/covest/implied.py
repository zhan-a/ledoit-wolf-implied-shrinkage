"""Jagannathan-Ma (2003) constraint-implied shrinkage: the extension (TARGETS.md T8, 9.10).

Per JM Proposition 1 (p. 1655), long-only and with no weight cap, the constraint-implied covariance
is Σ̃ = Σ̂ − (λ1ᵗ + 1λᵗ), with λ the KKT multipliers of the active non-negativity constraints of the
minimum-variance problem solved on Σ̂.

That form holds only while delta, the multipliers of the upper bounds, is zero. The 2003 proof omits
a fourth term and the 2019 note corrects it (Jagannathan, Ma and Zhang 2019, eq. (10); the uncapped
case on p. 8).

The intensities resolve Σ̃ onto the shrinkage line between S and each target (report/algebra.md
section 2). Every row is anchored at S, so rows are comparable and the sample-covariance row has
ρ_input = 0, the anchor the table is read against. Each ρ is reported with its residual, the share
of the displacement off the line.
"""

import numpy as np

from covest.optimize import KKT_TOL

# 1e-8 is tighter than the solver delivers
ACTIVE_TOL = KKT_TOL


class UpperBoundedWeightsNotSupported(NotImplementedError):
    """An active weight cap; the implemented form does not cover it."""


# Jagannathan, Ma and Zhang (2019), eq. (10)
def require_uncapped(delta, tol=ACTIVE_TOL):
    delta = np.asarray(delta, dtype=float)
    # absolute: the other sign must not slide through
    active = np.flatnonzero(np.abs(delta) > tol)
    if active.size == 0:
        return
    raise UpperBoundedWeightsNotSupported(
        f"{active.size} upper-bound multiplier(s) active "
        f"(largest |delta| {np.abs(delta).max():.3g} at index {int(np.abs(delta).argmax())}); "
        "S_tilde = S - (lambda 1' + 1 lambda') assumes delta = 0 and is wrong under a cap. "
        "The capped case needs the four-term form of Jagannathan, Ma and Zhang (2019), "
        "JF 74(5) 2689-2696, eq. (10): S_tilde = S + (delta 1' + 1 delta') "
        "- (lambda 1' + 1 lambda') - 2 w_bar (delta' 1)(1 1'). "
        "It is not implemented. A GMV round-trip catches a two-term S_tilde used under a cap "
        "(measured: max weight error 0.082 at p=12 with 6 caps binding) but is blind to the "
        "fourth term alone, which has the form c*11' and leaves every argmin unchanged. "
        "See TARGETS.md T8.4."
    )


def active_set(w, tol: float = ACTIVE_TOL) -> np.ndarray:
    """The active non-negativity constraints, read from the weights (9.8).

    Read from λ, "λ is zero off the active set" would hold by construction and pass a permuted λ.
    """
    return np.asarray(w, dtype=float) <= tol


def implied_covariance(Sigma_hat, lam, active, w, delta) -> np.ndarray:
    """Σ̃ = Σ̂ − (λ1ᵗ + 1λᵗ), long-only and uncapped (Jagannathan & Ma 2003, Prop. 1, p. 1655).

    `w` checks `active` against the weights; `delta` keeps a capped problem from reaching this.
    """
    require_uncapped(delta)
    Sigma_hat = np.asarray(Sigma_hat, dtype=float)
    lam = np.asarray(lam, dtype=float)
    active = np.asarray(active, dtype=bool)
    w = np.asarray(w, dtype=float)
    p = Sigma_hat.shape[0]
    if not (lam.size == active.size == w.size == p):
        raise ValueError(f"lengths {lam.size}, {active.size}, {w.size} against p = {p}")
    if not np.array_equal(active, active_set(w)):
        raise ValueError(
            "the active mask does not match the weights it should be read from; 9.8 defines it as "
            "{i : w_i <= KKT_TOL}, never from lambda"
        )
    off = ~active
    if off.any() and np.abs(lam[off]).max() > ACTIVE_TOL:
        raise ValueError(
            f"multiplier {np.abs(lam[off]).max():.3e} on an inactive constraint exceeds "
            f"{ACTIVE_TOL:.0e}; complementary slackness fails, so lambda and w disagree"
        )
    ones = np.ones(p)
    return Sigma_hat - (np.outer(lam, ones) + np.outer(ones, lam))


# report/algebra.md section 1: <A, B> = tr(A B') / p
def inner(A, B) -> float:
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if A.shape != B.shape:
        raise ValueError(f"inner product of mismatched shapes {A.shape} and {B.shape}")
    return float(np.sum(A * B) / A.shape[0])


def norm_sq(A) -> float:
    return inner(A, A)


def implied_intensities(Sigma_tilde, Sigma_hat, S, target) -> dict:
    """The three intensities, both residuals and cos θ (report/algebra.md section 2, TARGETS.md
    9.10).

    Returns rho_input, rho_constraint, rho_total, residual_input, residual_total, cos_theta, and
    rho_marginal. rho_marginal resolves the constraint's move on a line starting at Σ̂: what the
    constraint added to this matrix, on a different line per row, so not comparable across rows.

    A null ``rho`` means the target coincides with S, so no line exists to project onto. Values
    outside [0, 1] are returned unclipped.

    An empty active set gives ρ_constraint exactly 0.0 only when λ is exactly zero; a CLARABEL solve
    with an interior optimum returns duals at ~1e-14, so ρ_constraint comes back at ~9e-14. When
    Σ̃ − S is exactly zero while ‖D‖² > 0, residual_total is 0.0 while cos θ is nan, so
    ``residual_total == 1 - cos_theta**2`` fails in that one case.
    """
    Sigma_tilde = np.asarray(Sigma_tilde, dtype=float)
    Sigma_hat = np.asarray(Sigma_hat, dtype=float)
    S = np.asarray(S, dtype=float)
    target = np.asarray(target, dtype=float)

    D = target - S
    d2 = norm_sq(D)
    total_move = Sigma_tilde - S
    input_move = Sigma_hat - S
    constraint_move = Sigma_tilde - Sigma_hat

    out = {
        "d2": d2,
        "total_move_norm_sq": norm_sq(total_move),
        "input_move_norm_sq": norm_sq(input_move),
    }
    if d2 == 0.0:
        # the target is S, so the line is a point and no coefficient exists
        out.update(
            rho_input=None, rho_constraint=None, rho_total=None, rho_marginal=None,
            residual_input=None, residual_total=None, cos_theta=None,
        )
        return out

    rho_input = inner(input_move, D) / d2
    rho_constraint = inner(constraint_move, D) / d2
    rho_total = inner(total_move, D) / d2

    out.update(
        rho_input=rho_input,
        rho_constraint=rho_constraint,
        rho_total=rho_total,
        rho_marginal=_marginal(constraint_move, target, Sigma_hat),
        residual_input=_residual(input_move, rho_input, D),
        residual_total=_residual(total_move, rho_total, D),
        cos_theta=_cos(total_move, D),
    )
    return out


# Fraction of the displacement left over once its projection onto D is removed
def _residual(move, rho: float, D) -> float:
    denominator = norm_sq(move)
    if denominator == 0.0:
        return 0.0
    return norm_sq(move - rho * D) / denominator


def _cos(move, D) -> float:
    denominator = np.sqrt(norm_sq(move) * norm_sq(D))
    return inner(move, D) / denominator if denominator > 0.0 else float("nan")


# The constraint's move along a line anchored at Σ̂ (9.12 item 5)
def _marginal(constraint_move, target, Sigma_hat) -> float:
    D_marginal = np.asarray(target, dtype=float) - np.asarray(Sigma_hat, dtype=float)
    d2 = norm_sq(D_marginal)
    return inner(constraint_move, D_marginal) / d2 if d2 > 0.0 else float("nan")


def rho_constraint_closed_form(S, target, lam) -> float:
    """ρ_constraint = 2·1ᵗ(S − T)λ / (p‖D‖²), the closed form of report/algebra.md section 2.

    Independent of the projection, which it must match (9.10 item 6). ρ_constraint depends on λ
    only through the vector (S − T)1.
    """
    S = np.asarray(S, dtype=float)
    target = np.asarray(target, dtype=float)
    lam = np.asarray(lam, dtype=float)
    p = S.shape[0]
    d2 = norm_sq(target - S)
    if d2 == 0.0:
        return float("nan")
    ones = np.ones(p)
    return float(2.0 * ones @ (S - target) @ lam / (p * d2))
