"""The estimators' own shrinkage split as the constraint's (TARGETS.md section 10.1,
report/algebra.md section 3).

Reads stored tables only, nothing from French's archives, so CI runs it whole. u comes from the
stored row sums and d2, the coefficients from the stored extension and mechanism rows. Gates
U1, U2 and U3 run before anything is written.

    python experiments/run_mechanism_own.py [out_dir]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from covest import backtest, mechanism

DERIVED = Path(__file__).resolve().parents[1] / "data" / "derived"

ROW_SUMS_KEY = ("universe", "variant", "date", "target", "asset")
ROW_KEY = ("universe", "variant", "estimator", "constraint", "date", "target")
SUMMARY_KEY = ("variant", "estimator", "target")
WINDOW_KEY = ("universe", "variant", "date", "target")

# the identity line and its matched rows only (section 10.1, scope)
TARGET = "identity"
ESTIMATORS = ("lw_identity", "oas")

INPUTS = {
    "row_sums": "mechanism_row_sums.csv.gz",
    "mechanism_per_date": "mechanism_per_date.csv",
    "extension": "extension_per_date.csv",
}
FILES = {
    "per_date": "mechanism_own_per_date.csv",
    "summary": "mechanism_own_summary.csv",
}
PER_DATE_COLUMNS = [
    *ROW_KEY, "uniform_share_target", "rho_input", "rho_input_level", "rho_input_shape",
    "rho_constraint", "rho_level", "rho_shape", "ratio_whole", "ratio_shape",
]
SUMMARY_COLUMNS = [
    *SUMMARY_KEY, "n_months", "uniform_share_target_median", "uniform_share_target_q1",
    "uniform_share_target_q3", "uniform_share_target_min", "uniform_share_target_max",
    "own_level_share", "rho_input_shape_median", "rho_input_shape_q1", "rho_input_shape_q3",
    "ratio_whole_median", "ratio_whole_q1", "ratio_whole_q3", "ratio_shape_median", "ratio_shape_q1",
    "ratio_shape_q3", "ratio_of_medians_whole", "ratio_of_medians_shape",
    "months_ratio_shape_above_one", "months_ratio_shape_below_whole",
]

# TARGETS.md section 10.1
U1_TOL = 0.0
U2_RESIDUAL_MAX = 1e-20
U2_TOL = 1e-12
U3_TOL = 1e-12


# per_date (gate inputs included) and summary, from the three stored inputs
def tables(row_sums: pd.DataFrame, mechanism_per_date: pd.DataFrame, extension: pd.DataFrame) -> dict:
    # persisted asset order, so CI repeats every rounding
    g_frame = row_sums.sort_values(list(ROW_SUMS_KEY), kind="mergesort").reset_index(drop=True)
    g_at = g_frame.groupby(list(WINDOW_KEY), sort=False).indices
    g_all = g_frame["row_sum"].to_numpy(dtype=float)

    scope = extension[(extension["target"] == TARGET) & extension["estimator"].isin(ESTIMATORS)]
    joined = scope.merge(
        mechanism_per_date[[*ROW_KEY, "rho_level", "rho_shape", "share_v"]], on=list(ROW_KEY),
        how="inner", validate="one_to_one",
    )
    if len(joined) != len(scope):
        raise SystemExit(f"{len(scope) - len(joined)} extension rows have no mechanism row; nothing written")

    rows = []
    for r in joined.sort_values(list(ROW_KEY), kind="mergesort").itertuples(index=False):
        u = mechanism.uniform_share(g_all[g_at[(r.universe, r.variant, r.date, r.target)]], float(r.d2))
        rho_input = float(r.rho_input)
        rho_input_shape = rho_input * (1.0 - u)
        rows.append({
            **{k: getattr(r, k) for k in ROW_KEY},
            "uniform_share_target": u,
            "rho_input": rho_input,
            "rho_input_level": rho_input * u,
            "rho_input_shape": rho_input_shape,
            "rho_constraint": float(r.rho_constraint),
            "rho_level": float(r.rho_level),
            "rho_shape": float(r.rho_shape),
            "ratio_whole": float(r.rho_constraint) / rho_input,
            "ratio_shape": float(r.rho_shape) / rho_input_shape,
            "share_v": float(r.share_v),
            "residual_input": float(r.residual_input),
            "explicit_intensity": float(r.explicit_intensity),
        })
    per_date = pd.DataFrame(rows)
    return {"per_date": per_date, "summary": summary(per_date)}


def _q1(s: pd.Series) -> float:
    return s.quantile(0.25)


def _q3(s: pd.Series) -> float:
    return s.quantile(0.75)


# By variant, input matrix and target (TARGETS.md section 10.1)
def summary(per_date: pd.DataFrame) -> pd.DataFrame:
    spread = {}
    for column in ("rho_input_shape", "ratio_whole", "ratio_shape"):
        spread[f"{column}_median"] = (column, "median")
        spread[f"{column}_q1"] = (column, _q1)
        spread[f"{column}_q3"] = (column, _q3)
    flagged = per_date.assign(
        above_one=per_date["ratio_shape"] > 1.0,
        below_whole=per_date["ratio_shape"] < per_date["ratio_whole"],
    )
    out = (
        flagged.groupby(list(SUMMARY_KEY), sort=True)
        .agg(
            n_months=("uniform_share_target", "size"),
            uniform_share_target_median=("uniform_share_target", "median"),
            uniform_share_target_q1=("uniform_share_target", _q1),
            uniform_share_target_q3=("uniform_share_target", _q3),
            uniform_share_target_min=("uniform_share_target", "min"),
            uniform_share_target_max=("uniform_share_target", "max"),
            rho_input_level_mean=("rho_input_level", "mean"),
            rho_input_mean=("rho_input", "mean"),
            rho_constraint_median=("rho_constraint", "median"),
            rho_input_median=("rho_input", "median"),
            rho_shape_median=("rho_shape", "median"),
            months_ratio_shape_above_one=("above_one", "sum"),
            months_ratio_shape_below_whole=("below_whole", "sum"),
            **spread,
        )
        .reset_index()
    )
    # ratio of pooled means, as level_share
    out["own_level_share"] = out["rho_input_level_mean"] / out["rho_input_mean"]
    # the form of 9.14's 2.5x and 5.8x
    out["ratio_of_medians_whole"] = out["rho_constraint_median"] / out["rho_input_median"]
    out["ratio_of_medians_shape"] = out["rho_shape_median"] / out["rho_input_shape_median"]
    return out[SUMMARY_COLUMNS]


# Largest miss / scale; SystemExit naming the first row over tol, a nan counting as over
def _gate(name: str, frame: pd.DataFrame, key, miss, scale, tol: float, what: str) -> float:
    miss = np.asarray(miss, dtype=float)
    scale = np.broadcast_to(np.asarray(scale, dtype=float), miss.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(scale > 0.0, miss / scale, np.where(miss == 0.0, 0.0, np.inf))
    over = np.flatnonzero(~(ratio <= tol))
    if over.size:
        i = over[0]
        row = " ".join(str(frame[k].iloc[i]) for k in key)
        raise SystemExit(
            f"{name} fails at {row}: {what} = {miss[i]:.3e}, allowed {tol:.0e} x {scale[i]:.3e}; "
            "nothing written"
        )
    return float(ratio.max()) if ratio.size else 0.0


# U1: one d2 per window and target across the four input matrices, exactly
def gate_u1(extension: pd.DataFrame) -> float:
    d2 = extension[extension["target"] == TARGET].groupby(list(WINDOW_KEY), sort=True)["d2"]
    rows = pd.concat({"spread": d2.max() - d2.min(), "d2": d2.max().abs()}, axis=1).reset_index()
    return _gate("U1", rows, WINDOW_KEY, rows["spread"], rows["d2"], U1_TOL,
                 "max d2 - min d2 over the four matrices")


# U2: the estimator's own move lies on the line, so rho_input u is its uniform part's coefficient
def gate_u2(per_date: pd.DataFrame) -> tuple[float, float]:
    residual = _gate("U2", per_date, ROW_KEY, per_date["residual_input"], 1.0, U2_RESIDUAL_MAX,
                     "residual_input")
    explicit = per_date["explicit_intensity"]
    intensity = _gate("U2", per_date, ROW_KEY, (per_date["rho_input"] - explicit).abs(), explicit.abs(),
                      U2_TOL, "|rho_input - explicit_intensity|")
    return residual, intensity


# U3: 0 < u <= share_v of the same window, as 11' lies in V; (min u, max (u - share_v) / share_v)
def gate_u3(per_date: pd.DataFrame) -> tuple[float, float]:
    u = per_date["uniform_share_target"].to_numpy(dtype=float)
    # nan fails too
    not_positive = np.flatnonzero(~(u > 0.0))
    if not_positive.size:
        i = not_positive[0]
        row = " ".join(str(per_date[k].iloc[i]) for k in ROW_KEY)
        raise SystemExit(f"U3 fails at {row}: u = {u[i]:.3e} is not positive; nothing written")
    over = _gate("U3", per_date, ROW_KEY, u - per_date["share_v"], per_date["share_v"], U3_TOL,
                 "u - share_v")
    return float(u.min()), over


def main(out: Path = DERIVED) -> dict:
    out = Path(out)
    inputs = {name: backtest.read_csv(DERIVED / file) for name, file in INPUTS.items()}

    u1 = gate_u1(inputs["extension"])
    t = tables(**inputs)
    residual, intensity = gate_u2(t["per_date"])
    u_min, u_over = gate_u3(t["per_date"])
    maxima = {
        "U1 (max d2 - min d2) / d2 over the four matrices": (u1, U1_TOL),
        "U2 residual_input": (residual, U2_RESIDUAL_MAX),
        "U2 |rho_input - explicit_intensity| / explicit_intensity": (intensity, U2_TOL),
        "U3 (u - share_v) / share_v": (u_over, U3_TOL),
    }

    out.mkdir(parents=True, exist_ok=True)
    backtest.write_csv(out / FILES["per_date"], t["per_date"][PER_DATE_COLUMNS], sort_on=ROW_KEY)
    backtest.write_csv(out / FILES["summary"], t["summary"], sort_on=SUMMARY_KEY)

    print(f"{len(t['per_date'])} rows\n")
    for label, (observed, tol) in maxima.items():
        print(f"{label:<58} {observed:>10.3e}   tol {tol:.0e}")
    print(f"{'U3 min u':<58} {u_min:>10.3e}   above 0")
    centred = t["summary"][t["summary"]["variant"] == "centred"].set_index(list(SUMMARY_KEY))
    print()
    print(centred.astype(float).T.to_string(float_format=lambda x: f"{x:.6g}"))
    print(f"\nwrote {len(FILES)} files to {out}")
    return {"maxima": maxima, "u_min": u_min, **t}


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DERIVED)
