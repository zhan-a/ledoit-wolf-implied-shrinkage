"""Rolling minimum-variance backtest engine (TARGETS.md T7, mechanics in section 9).

**INFRASTRUCTURE.** A free-data analogue of the portfolio results in the Ledoit-Wolf and
Jagannathan-Ma literature, on portfolio-level academic data with no transaction costs.

Design (TARGETS.md section 9): one universe (49 industries, D1), 120-month window ending the month
before evaluation, monthly rebalance, hold one month, nine strategy rows, two centring variants.
"""

import gzip
import hashlib
import json
import platform

import numpy as np
import pandas as pd

from covest import estimators, optimize
from covest.optimize import KKT_TOL

UNIVERSE = "49_industries"
VARIANTS = ("centred", "uncentred")
CONSTRAINTS = ("unconstrained", "long_only")

# 9.2, package-wide
P_MIN = 3
WINDOW = 120

# T6.1's tolerance, tighter than KKT_TOL (9.6)
CLOSED_FORM_TOL = 1e-12

# C3's positive variance: pandas returns ~5e-35 on an exactly constant column, so the floor is
# relative to the column's magnitude
VAR_FLOOR_EPS = 64 * np.finfo(float).eps

MONTHS_PER_YEAR = 12

INFRASTRUCTURE = (
    "INFRASTRUCTURE: a free-data analogue of the published portfolio backtests, on portfolio-level "
    "academic data with no transaction costs."
)

# 9.3; sample first, so its per-asset row is T8.3's anchor
ESTIMATORS = ("sample", "lw_identity", "lw_const_corr", "oas")
EQUAL_WEIGHT = "equal_weight"

# 9.3, what T7.4 compares the run against
DECLARED = tuple((e, c) for e in ESTIMATORS for c in CONSTRAINTS) + ((EQUAL_WEIGHT, "none"),)

# 9.7; the per-asset file appends `asset`
KEY = ("universe", "variant", "estimator", "constraint", "date")


def estimate(name: str, X: np.ndarray) -> tuple[np.ndarray, float, float]:
    """One estimator by name: (Sigma_hat, intensity, non_degeneracy).

    The non-degeneracy quantity is the one 9.8 persists for T8: d² for the identity-target
    estimators, γ̂ = ‖F − S‖² for the constant-correlation one, nan for the sample row (no target).
    """
    S = estimators.sample_cov(X)
    if name == "sample":
        return S, 0.0, float("nan")
    if name == "lw_identity":
        Sigma, rho = estimators.lw_identity(X)
        return Sigma, rho, estimators.lw_scalars(X)["d2"]
    if name == "lw_const_corr":
        Sigma, delta = estimators.lw_const_corr(X)
        F, _ = estimators.const_corr_target(X)
        return Sigma, delta, float(np.sum((F - S) ** 2))
    if name == "oas":
        Sigma, rho = estimators.oas(X)
        return Sigma, rho, estimators.lw_scalars(X)["d2"]
    raise KeyError(f"unknown estimator {name!r}; declared set is {ESTIMATORS}")


def build_window(returns: pd.DataFrame, rf: pd.Series, variant: str) -> np.ndarray:
    """The one array every estimator sees: excess returns over the window, centred or not (9.1).

    The only place centring happens in this package. `returns` is already the window, restricted to
    admitted columns; the caller owns admission.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant {variant!r} not in {VARIANTS}")
    excess = returns.sub(rf.reindex(returns.index), axis=0)
    if excess.isna().to_numpy().any():
        raise ValueError("window carries missing values; admission must run first (C3, 9.2)")
    X = excess.to_numpy(dtype=float)
    if variant == "centred":
        X = X - X.mean(axis=0)
    return X


# SHA-256 of the window, so the extension can prove it rebuilt the array the QP solved
def window_hash(X: np.ndarray) -> str:
    a = np.ascontiguousarray(np.asarray(X, dtype=float))
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def admissible(returns: pd.DataFrame, rf: pd.Series, t) -> list[str]:
    """Columns admissible at month t, per C3 and 9.2.

    A complete 120-month window ending at t−1, positive window variance, and a present return at t,
    so that a realised return cannot be a silent NaN. Ordered as in `returns.columns`, the asset
    order every per-asset row uses.
    """
    idx = returns.index
    pos = idx.get_loc(t)
    if pos < WINDOW:
        return []
    window = returns.iloc[pos - WINDOW : pos]
    complete = window.notna().all(axis=0)
    scale = np.maximum(window.abs().max(axis=0).to_numpy(), np.finfo(float).tiny)
    positive = window.var(axis=0, ddof=0).to_numpy() > (VAR_FLOOR_EPS * scale) ** 2
    present_at_t = returns.loc[t].notna()
    keep = complete & pd.Series(positive, index=window.columns) & present_at_t
    return [c for c in returns.columns if bool(keep.get(c, False))]


# T7.1's per-rebalance window assertions
def check_window(index, t, window_index) -> None:
    if len(window_index) != WINDOW:
        raise ValueError(f"window at {t} has {len(window_index)} months, not {WINDOW}")
    if not window_index[-1] < t:
        raise ValueError(f"window at {t} ends at {window_index[-1]}, which is not before t")
    expected = pd.period_range(window_index[0], periods=WINDOW, freq="M")
    if not window_index.equals(expected):
        raise ValueError(f"window at {t} is not a contiguous monthly index from {window_index[0]}")


def drifted_weights(w_prev: pd.Series, r_prev: pd.Series, port_return: float) -> pd.Series:
    """Last month's weights carried forward by their own returns (9.5).

    For a fully invested portfolio Σⱼwⱼ(1+Rⱼ) = 1 + r, so a non-positive denominator and a −100%
    portfolio return are the same event; it raises, and it is reachable on unconstrained rows.
    """
    if port_return <= -1.0:
        raise ValueError(
            f"portfolio return {port_return:.6f} at or below -100%: the drift denominator "
            "1 + r is non-positive, so turnover is undefined (9.5)"
        )
    return w_prev * (1.0 + r_prev.reindex(w_prev.index)) / (1.0 + port_return)


# One-way turnover against the drifted previous weights, aligned on the union (9.5)
def turnover(w_prev: pd.Series, r_prev: pd.Series, port_return: float, w_now: pd.Series) -> float:
    drifted = drifted_weights(w_prev, r_prev, port_return)
    names = drifted.index.union(w_now.index)
    a = drifted.reindex(names).fillna(0.0)
    b = w_now.reindex(names).fillna(0.0)
    return 0.5 * float(np.abs(b - a).sum())


def _solve(constraint: str, Sigma: np.ndarray) -> dict:
    if constraint == "unconstrained":
        w = optimize.gmv_closed_form(Sigma)
        return {"w": w, "lam": None, "nu": float(w @ Sigma @ w)}
    if constraint == "long_only":
        r = optimize.gmv_long_only(Sigma)
        return {"w": r["w"], "lam": r["lam"], "nu": r["nu"]}
    raise KeyError(f"unknown constraint {constraint!r}")


def _check_weights(constraint: str, w: np.ndarray, p: int) -> None:
    """T7.7 and 9.6. Leverage is bounded on long-only rows only.

    Extreme unconstrained leverage is the Jagannathan-Ma phenomenon under study, so it is reported
    and not gated.
    """
    if constraint == "long_only":
        if abs(w.sum() - 1.0) > KKT_TOL:
            raise ValueError(f"long-only budget off by {abs(w.sum() - 1.0):.3e} > {KKT_TOL:.0e}")
        if w.min() < -KKT_TOL:
            raise ValueError(f"long-only weight {w.min():.3e} below -{KKT_TOL:.0e}")
        # a conforming solve breaks the 2p bound at p = 49 (9.12 item 4)
        bound = 1.0 + (2 * p + 1) * KKT_TOL
        if np.abs(w).sum() > bound:
            raise ValueError(f"long-only gross leverage {np.abs(w).sum():.6f} exceeds {bound:.6f}")
        return
    if abs(w.sum() - 1.0) > CLOSED_FORM_TOL:
        raise ValueError(f"closed-form budget off by {abs(w.sum() - 1.0):.3e}")


def _conditioning(Sigma: np.ndarray) -> tuple[float, float, float]:
    """λ_min, λ_max, κ by eigvalsh; no np.linalg.cond, ridge or pinv (9.6).

    Applies to what the engine hands the optimizer, not to T8.1's round trip, whose Σ̃ is
    indefinite.
    """
    eig = np.linalg.eigvalsh(Sigma)
    lo, hi = float(eig.min()), float(eig.max())
    if lo <= 0.0:
        raise ValueError(
            f"matrix handed to the optimizer has min eigenvalue {lo:.3e}; T6.6 forbids "
            "regularizing it, so diagnose the window instead"
        )
    return lo, hi, hi / lo


def _weight_diagnostics(w: np.ndarray) -> dict:
    return {
        "w_max": float(w.max()),
        "w_min": float(w.min()),
        "gross_leverage": float(np.abs(w).sum()),
        "short_weight": float(-w[w < 0].sum()) if (w < 0).any() else 0.0,
        "n_nonzero": int((np.abs(w) > KKT_TOL).sum()),
    }


def run_backtest(
    returns: pd.DataFrame,
    rf: pd.Series,
    variant: str = "centred",
    universe: str = UNIVERSE,
) -> dict:
    """Per-date rows, per-asset rows, and the skipped-month record.

    `returns` may be truncated: T7.1 calls `run_backtest(returns.loc[:t], ...)` and requires the
    row for month t to be unchanged, which holds because every quantity at t is a function of the
    window ending at t−1 and of month t alone.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant {variant!r} not in {VARIANTS}")
    per_date: list[dict] = []
    per_asset: list[dict] = []
    skipped: list[dict] = []
    # keyed by (estimator, constraint): last month's weights, that month's asset returns, return
    previous: dict[tuple[str, str], tuple[pd.Series, pd.Series, float]] = {}

    for pos, t in enumerate(returns.index):
        if pos < WINDOW:
            continue
        if pd.isna(rf.get(t, np.nan)):
            skipped.append({"date": str(t), "reason": "risk-free rate missing at t", "n_admitted": 0})
            continue
        if rf.reindex(returns.index[pos - WINDOW : pos]).isna().any():
            # else build_window raises on a hole C3 does not check
            skipped.append(
                {"date": str(t), "reason": "risk-free rate missing inside the window", "n_admitted": 0}
            )
            continue
        cols = admissible(returns, rf, t)
        if len(cols) < P_MIN:
            skipped.append(
                {"date": str(t), "reason": f"only {len(cols)} admissible columns", "n_admitted": len(cols)}
            )
            continue

        window = returns.iloc[pos - WINDOW : pos][cols]
        check_window(returns.index, t, window.index)
        X = build_window(window, rf, variant)
        digest = window_hash(X)
        realised = returns.loc[t, cols]
        p = len(cols)

        rows = []
        for name in ESTIMATORS:
            Sigma, intensity, non_degeneracy = estimate(name, X)
            lo, hi, kappa = _conditioning(Sigma)
            for constraint in CONSTRAINTS:
                sol = _solve(constraint, Sigma)
                _check_weights(constraint, sol["w"], p)
                rows.append((name, constraint, sol, intensity, non_degeneracy, lo, hi, kappa))
        w_eq = np.full(p, 1.0 / p)
        rows.append(
            (EQUAL_WEIGHT, "none", {"w": w_eq, "lam": None, "nu": float("nan")},
             float("nan"), float("nan"), float("nan"), float("nan"), float("nan"))
        )

        for name, constraint, sol, intensity, non_degeneracy, lo, hi, kappa in rows:
            w = pd.Series(sol["w"], index=cols)
            r_port = float(w @ realised)
            key = {
                "universe": universe,
                "variant": variant,
                "estimator": name,
                "constraint": constraint,
                "date": str(t),
            }
            prev = previous.get((name, constraint))
            turn = float("nan")
            if prev is not None:
                turn = turnover(prev[0], prev[1], prev[2], w)
            previous[(name, constraint)] = (w, realised, r_port)

            per_date.append(
                {
                    **key,
                    "p_t": p,
                    "return_net": r_port,
                    "return_excess": r_port - float(rf.loc[t]),
                    "turnover": turn,
                    "intensity": intensity,
                    "lambda_min": lo,
                    "lambda_max": hi,
                    "condition_number": kappa,
                    "non_degeneracy": non_degeneracy,
                    "nu": sol["nu"],
                    "window_sha256": digest,
                    **_weight_diagnostics(sol["w"]),
                }
            )
            lam = sol["lam"]
            if lam is None:
                continue  # no multipliers to persist; per-date carries the weight diagnostics
            _check_multipliers(lam, sol["w"], p, non_degeneracy, name)
            active = sol["w"] <= KKT_TOL  # from the weights (9.8)
            for i, asset in enumerate(cols):
                per_asset.append(
                    {
                        **key,
                        "asset": asset,
                        "w": float(sol["w"][i]),
                        "lam": float(lam[i]),
                        "active": bool(active[i]),
                        "w_upper": None,
                    }
                )

    return {
        "per_date": pd.DataFrame(per_date),
        "per_asset": pd.DataFrame(per_asset),
        "skipped": pd.DataFrame(skipped, columns=["date", "reason", "n_admitted"]),
    }


# 9.8's write-time gates on long-only rows, before anything is persisted
def _check_multipliers(lam, w, p: int, non_degeneracy: float, name: str) -> None:
    lam = np.asarray(lam, dtype=float)
    if not (len(lam) == len(w) == p):
        raise ValueError(f"lambda/weight length mismatch: {len(lam)}, {len(w)}, p_t = {p}")
    slack = float(np.abs(lam * w).max())
    if slack > KKT_TOL:
        raise ValueError(f"complementary slackness {slack:.3e} > {KKT_TOL:.0e}")
    if lam.min() < -KKT_TOL:
        raise ValueError(f"multiplier {lam.min():.3e} below -{KKT_TOL:.0e}")
    if name != "sample" and not non_degeneracy > 0.0:
        raise ValueError(f"{name}: non-degeneracy quantity {non_degeneracy:.3e} is not positive")


# Mean over the non-nan entries, nan if there are none, without numpy's empty-slice warning
def _nanmean(values: np.ndarray) -> float:
    kept = values[~np.isnan(values)]
    return float(kept.mean()) if kept.size else float("nan")


# The reported table, computed from the stored per-date rows (9.4, 9.7)
def metrics(per_date: pd.DataFrame) -> pd.DataFrame:
    out = []
    grouped = per_date.groupby(["universe", "variant", "estimator", "constraint"], sort=True)
    for keys, frame in grouped:
        frame = frame.sort_values("date")
        excess = frame["return_excess"].to_numpy(dtype=float)
        net = frame["return_net"].to_numpy(dtype=float)
        sd_raw = float(np.std(excess, ddof=1))
        sd_excess = sd_raw * np.sqrt(MONTHS_PER_YEAR)
        sharpe = float(excess.mean() / sd_raw * np.sqrt(MONTHS_PER_YEAR)) if sd_raw > 0 else float("nan")
        out.append(
            {
                **dict(zip(["universe", "variant", "estimator", "constraint"], keys)),
                "n_months": len(frame),
                "sd_ann_excess": sd_excess,
                "sd_ann_net": float(np.std(net, ddof=1) * np.sqrt(MONTHS_PER_YEAR)),
                "sharpe_ann": sharpe,
                # the mean over n_dates - 1: the first rebalance has no predecessor
                "turnover_mean": _nanmean(frame["turnover"].to_numpy(dtype=float)),
                "gross_leverage_mean": float(frame["gross_leverage"].mean()),
                "gross_leverage_max": float(frame["gross_leverage"].max()),
                "condition_number_median": float(frame["condition_number"].median()),
                "intensity_mean": float(frame["intensity"].mean()),
                "w_max_mean": float(frame["w_max"].mean()),
            }
        )
    return pd.DataFrame(out)


# Provenance that travels with the tables, carrying the INFRASTRUCTURE sentence (9.7)
def sidecar(result: dict, variant: str, archives: dict) -> dict:
    per_date = result["per_date"]
    return {
        "label": INFRASTRUCTURE,
        "universe": UNIVERSE,
        "variant": variant,
        "window": WINDOW,
        "p_min": P_MIN,
        "estimators": list(ESTIMATORS),
        "constraints": list(CONSTRAINTS),
        "reference_row": EQUAL_WEIGHT,
        "first_evaluation_month": str(per_date["date"].min()) if len(per_date) else None,
        "last_evaluation_month": str(per_date["date"].max()) if len(per_date) else None,
        "n_months": int(per_date["date"].nunique()) if len(per_date) else 0,
        "n_skipped": int(len(result["skipped"])),
        "vintage_sha256": dict(sorted(archives.items())),
        "key_tuple": list(KEY),
        # bytes reproduce only on the writing platform: a float reduction differs in the last bit
        # across BLAS builds
        "platform": generating_platform(),
    }


def generating_platform() -> dict:
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


def write_json(path, payload: dict) -> None:
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")


# 9.7: exact IEEE-754 round-trip, for T7.8's byte-identity gate
FLOAT_FORMAT = "%.16e"


# One serialisation policy: %.16e, explicit row order, \n, no index, no timestamp (9.7)
def to_csv_bytes(frame: pd.DataFrame, sort_on=KEY) -> bytes:
    if sort_on and len(frame):
        frame = frame.sort_values(list(sort_on), kind="mergesort")
    text = frame.to_csv(index=False, float_format=FLOAT_FORMAT, lineterminator="\n")
    return text.encode()


def read_csv(path) -> pd.DataFrame:
    """Read a stored table back without losing a bit (9.7).

    pandas' default and "high" parsers are both lossy at the 17th significant digit, so %.16e read
    back without `float_precision="round_trip"` returns a different double. T8 reads lambda back at
    KKT_TOL scale.
    """
    return pd.read_csv(path, float_precision="round_trip")


def write_csv(path, frame: pd.DataFrame, sort_on=KEY, compress: bool = False) -> None:
    payload = to_csv_bytes(frame, sort_on=sort_on)
    if compress:
        payload = gzip.compress(payload, mtime=0)  # mtime=0, else the bytes carry the clock
    with open(path, "wb") as fh:
        fh.write(payload)
