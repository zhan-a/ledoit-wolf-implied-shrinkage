"""Portfolio optimization layer (TARGETS.md T6), with the KKT multipliers the extension reads.

Settings: TARGETS.md section 7. The objective carries a one-half, so the multipliers are
Jagannathan-Ma's; non-negativity is a constraint object, because the variable attribute yields no
dual; and a status other than optimal raises, because duals are populated even after an infeasible
solve.
"""

import cvxpy as cp
import numpy as np

# T6.3; every gate is a multiple of it
KKT_TOL = 1e-6

# TARGETS.md section 7
CLARABEL_OPTS = {"tol_gap_abs": 1e-13, "tol_gap_rel": 1e-13, "tol_feas": 1e-13, "max_iter": 400}
OSQP_OPTS = {"eps_abs": 1e-10, "eps_rel": 1e-10, "max_iter": 100_000, "polishing": True}


# no ridge (T6.6)
def _require_positive_definite(Sigma: np.ndarray) -> np.ndarray:
    eig = np.linalg.eigvalsh(Sigma)
    if eig.min() <= 0.0:
        raise ValueError(
            f"Sigma is not positive definite: min eigenvalue {eig.min():.3e}, "
            f"condition number {eig.max() / abs(eig.min()) if eig.min() else float('inf'):.3e}. "
            "T6.6 forbids regularizing it; diagnose the input instead."
        )
    return eig


def gmv_closed_form(Sigma) -> np.ndarray:
    Sigma = np.asarray(Sigma, dtype=float)
    _require_positive_definite(Sigma)
    ones = np.ones(Sigma.shape[0])
    z = np.linalg.solve(Sigma, ones)
    return z / (ones @ z)


def solve_qp(Sigma, nonneg: bool = True, w_upper=None, solver: str = "CLARABEL") -> dict:
    """Minimum-variance QP with the multipliers of every constraint it carries.

    Solved on Sigma rescaled to unit average variance, so the solver's absolute tolerances hold at
    the data's scale; the weights are scale-invariant and the multipliers are scaled back.
    """
    Sigma = np.asarray(Sigma, dtype=float)
    eig = _require_positive_definite(Sigma)
    p = Sigma.shape[0]
    scale = float(np.trace(Sigma) / p)
    S = Sigma / scale

    w = cp.Variable(p)  # nonneg=True would leave no dual to read
    budget = cp.sum(w) == 1
    constraints = [budget]
    nonneg_con = None
    cap_con = None
    if nonneg:
        nonneg_con = w >= 0
        constraints.append(nonneg_con)
    if w_upper is not None:
        cap_con = w <= w_upper
        constraints.append(cap_con)

    problem = cp.Problem(cp.Minimize(0.5 * cp.quad_form(w, S)), constraints)
    opts = CLARABEL_OPTS if solver == "CLARABEL" else OSQP_OPTS
    problem.solve(solver=solver, **opts)
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f"solver status {problem.status!r}, not optimal; duals are meaningless")

    lam = np.asarray(nonneg_con.dual_value, dtype=float).ravel() * scale if nonneg else np.zeros(p)
    delta = np.asarray(cap_con.dual_value, dtype=float).ravel() * scale if cap_con is not None else np.zeros(p)
    return {
        "w": np.asarray(w.value, dtype=float).ravel(),
        "lam": lam,
        "delta": delta,
        "nu": -float(budget.dual_value) * scale,
        "solver": solver,
        "status": problem.status,
        "condition_number": float(eig.max() / eig.min()),
    }


# Long-only minimum-variance weights, lambda on the no-short constraints, delta on any caps
def gmv_long_only(Sigma, w_upper=None, solver: str = "CLARABEL") -> dict:
    return solve_qp(Sigma, nonneg=True, w_upper=w_upper, solver=solver)


# Every optimality condition, as absolute residuals (T6.3)
def kkt_residuals(Sigma, w, lam, delta, nu, w_upper=None) -> dict:
    Sigma = np.asarray(Sigma, dtype=float)
    w = np.asarray(w, dtype=float)
    lam = np.asarray(lam, dtype=float)
    delta = np.asarray(delta, dtype=float)
    stationarity = Sigma @ w - nu - lam + delta
    residuals = {
        "budget": abs(float(w.sum()) - 1.0),
        "nonneg": float(max(0.0, -w.min())),
        "lam_sign": float(max(0.0, -lam.min())),
        "delta_sign": float(max(0.0, -delta.min())),
        "slack_lam": float(np.abs(lam * w).max()),
        "stationarity": float(np.abs(stationarity).max()),
    }
    if w_upper is not None:
        residuals["cap"] = float(max(0.0, (w - w_upper).max()))
        residuals["slack_delta"] = float(np.abs(delta * (w_upper - w)).max())
    return residuals


def gmv_long_only_independent(Sigma, tol: float = 1e-12, max_iter: int = 500) -> dict:
    """The T6.4 cross-check: an active-set solver using no convex-optimization library.

    SLSQP cannot hold T6.4's tolerance.
    """
    Sigma = np.asarray(Sigma, dtype=float)
    _require_positive_definite(Sigma)
    p = Sigma.shape[0]
    free = np.ones(p, dtype=bool)
    for _ in range(max_iter):
        idx = np.flatnonzero(free)
        ones = np.ones(idx.size)
        z = np.linalg.solve(Sigma[np.ix_(idx, idx)], ones)
        w_free = z / (ones @ z)
        if w_free.min() < -tol:
            free[idx[int(np.argmin(w_free))]] = False
            continue
        w = np.zeros(p)
        w[idx] = np.maximum(w_free, 0.0)
        nu = float(w @ Sigma @ w)  # lambda' w = 0, so nu is the variance
        lam = Sigma @ w - nu
        lam[idx] = 0.0
        if free.sum() < p and lam.min() < -tol:
            free[int(np.argmin(lam))] = True
            continue
        return {"w": w, "lam": lam, "delta": np.zeros(p), "nu": nu, "solver": "active-set"}
    raise RuntimeError("active-set iteration did not converge")
