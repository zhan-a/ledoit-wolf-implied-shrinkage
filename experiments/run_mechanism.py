"""The constraint's coefficient by asset (TARGETS.md section 10, algebra in report/algebra.md
section 3).

Re-solves nothing: lambda and w are the stored per-asset table, ||D||^2 and cos theta the
stored extension rows. S and both targets are rebuilt through the engine's window builder, every
window hash-checked. Gates M1, M2, M3 and M5 run before anything is written.

    python experiments/run_mechanism.py [out_dir]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from covest import backtest, estimators, implied, mechanism
from covest.data import french

DERIVED = Path(__file__).resolve().parents[1] / "data" / "derived"

ROW_SUMS_KEY = ("universe", "variant", "date", "target", "asset")
ROW_KEY = ("universe", "variant", "estimator", "constraint", "date", "target")
ASSET_KEY = ("universe", "variant", "estimator", "constraint", "target", "asset")
SUMMARY_KEY = ("variant", "estimator", "target")
WINDOW_KEY = ("universe", "variant", "date", "target")

FILES = {
    "row_sums": "mechanism_row_sums.csv.gz",
    "per_date": "mechanism_per_date.csv",
    "by_asset": "mechanism_by_asset.csv",
    "summary": "mechanism_summary.csv",
}
PER_DATE_COLUMNS = [
    *ROW_KEY, "n_active", "rho_constraint_sum", "rho_level", "rho_shape", "rho_held", "concordance",
    "n_effective", "n_active_negative_row_sum", "share_v", "aim",
]
SUMMARY_COLUMNS = [
    *SUMMARY_KEY, "n_months", "rho_constraint_sum_mean", "rho_level_mean", "rho_shape_mean",
    "rho_level_median", "rho_level_q1", "rho_level_q3", "rho_shape_median", "rho_shape_q1",
    "rho_shape_q3", "concordance_median", "concordance_q1", "concordance_q3", "n_effective_median",
    "months_negative_active_row_sum", "rho_held_max_abs", "level_share", "share_v_median",
    "share_v_q1", "share_v_q3", "aim_median", "aim_q1", "aim_q3",
]

# TARGETS.md section 10
M1_TOL = 1e-10
M2_TOL = 1e-14
M3_ROW_TOL = 1e-12
M3_SHARE_TOL = 1e-12
M3_COS_TOL = 1e-10
M5_TOL = 1e-12


# g, and what M2 and M3 check on one window and target
def window_row(S, T) -> tuple[np.ndarray, dict]:
    D = T - S
    g = mechanism.row_sums(S, T)
    P = mechanism.projection_v(D)
    return g, {
        "d2_rebuilt": implied.norm_sq(D),
        "row_sum_residual": float(np.abs(np.sum(D - P, axis=1)).max()),
        "max_abs_g": float(np.abs(g).max()),
        "share_explicit": implied.norm_sq(P) / implied.norm_sq(D),
    }


# Row sums per window, target and asset; one row per window and target for M2 and M3
def rebuild(extension: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    french.verify_archives()
    industries = french.load_49_industries()
    rf = french.load_rf()
    panel = industries.loc[french.coverage(industries)["first_full_month"] :]

    sums, windows = [], []
    for (universe, variant, date), stored in extension.groupby(
        ["universe", "variant", "date"], sort=True
    ):
        t = pd.Period(date, freq="M")
        pos = panel.index.get_loc(t)
        cols = backtest.admissible(panel, rf, t)
        X = backtest.build_window(panel.iloc[pos - backtest.WINDOW : pos][cols], rf, variant)
        digest = backtest.window_hash(X)
        if not (stored["window_sha256"] == digest).all():
            raise SystemExit(
                f"M2 fails at {variant} {date}: rebuilt window hash {digest} is not the stored "
                "one; nothing written"
            )
        S = estimators.sample_cov(X)
        p = S.shape[0]
        targets = {
            "identity": np.eye(p) * np.trace(S) / p,
            "const_corr": estimators.const_corr_target(X)[0],
        }
        for which, T in targets.items():
            g, row = window_row(S, T)
            where = {"universe": universe, "variant": variant, "date": date, "target": which}
            windows.append({**where, "window_sha256": digest, **row})
            sums.append(pd.DataFrame({**where, "asset": cols, "row_sum": g}))
    return pd.concat(sums, ignore_index=True), pd.DataFrame(windows)


# per_date (gate inputs included), by_asset and summary, from the three persisted inputs
def tables(row_sums: pd.DataFrame, per_asset: pd.DataFrame, extension: pd.DataFrame) -> dict:
    # persisted asset order, so CI repeats every rounding
    g_frame = row_sums.sort_values(list(ROW_SUMS_KEY), kind="mergesort").reset_index(drop=True)
    m_frame = per_asset.sort_values([*backtest.KEY, "asset"], kind="mergesort").reset_index(drop=True)
    g_at = g_frame.groupby(list(WINDOW_KEY), sort=False).indices
    m_at = m_frame.groupby(list(backtest.KEY), sort=False).indices
    g_all = g_frame["row_sum"].to_numpy(dtype=float)
    g_names = g_frame["asset"].to_numpy(dtype=object)
    lam_all = m_frame["lam"].to_numpy(dtype=float)
    w_all = m_frame["w"].to_numpy(dtype=float)
    m_names = m_frame["asset"].to_numpy(dtype=object)

    rows, names, parts = [], [], []
    for r in extension.sort_values(list(ROW_KEY), kind="mergesort").itertuples(index=False):
        gi = g_at[(r.universe, r.variant, r.date, r.target)]
        mi = m_at[(r.universe, r.variant, r.estimator, r.constraint, r.date)]
        if not np.array_equal(g_names[gi], m_names[mi]):
            raise SystemExit(f"{r.variant} {r.estimator} {r.date} {r.target}: row sums and "
                             "multipliers name different assets; nothing written")
        g, lam, w, d2 = g_all[gi], lam_all[mi], w_all[mi], float(r.d2)
        active = implied.active_set(w)
        c = mechanism.contributions(lam, g, d2)
        rows.append({
            **{k: getattr(r, k) for k in ROW_KEY},
            "n_active": int(active.sum()),
            "rho_constraint_sum": mechanism.rho_constraint_sum(lam, g, d2),
            "rho_level": mechanism.rho_level(lam, g, d2),
            "rho_shape": mechanism.rho_shape(lam, g, d2),
            "rho_held": mechanism.rho_held(c, active),
            "concordance": mechanism.concordance(c, active),
            "n_effective": mechanism.n_effective(c, active),
            "n_active_negative_row_sum": int(np.sum(active & (g < 0.0))),
            "share_v": mechanism.share_v(g, d2),
            # sample rows only (TARGETS.md section 10, item 8)
            "aim": mechanism.aim(lam, g, d2) if r.estimator == "sample" else float("nan"),
            "abs_sum": float(np.sum(np.abs(c))),
            "rho_constraint": float(r.rho_constraint),
            "cos_theta": float(r.cos_theta),
        })
        names.append(g_names[gi])
        parts.append((c, g, np.where(active, lam, np.nan), active))

    per_date = pd.DataFrame(rows)
    sizes = [len(n) for n in names]
    long = pd.DataFrame({k: np.repeat(per_date[k].to_numpy(), sizes) for k in ROW_KEY})
    long["asset"] = np.concatenate(names)
    for i, column in enumerate(("c", "row_sum", "lam_active", "active")):
        long[column] = np.concatenate([part[i] for part in parts])
    long["negative"] = long["row_sum"] < 0.0
    by_asset = (
        long.groupby(list(ASSET_KEY), sort=True)
        .agg(
            months_active=("active", "sum"),
            mean_contribution=("c", "mean"),
            median_row_sum=("row_sum", "median"),
            median_lambda_active=("lam_active", "median"),
            months_negative_row_sum=("negative", "sum"),
        )
        .reset_index()
    )
    return {"per_date": per_date, "by_asset": by_asset, "summary": summary(per_date)}


def _q1(s: pd.Series) -> float:
    return s.quantile(0.25)


def _q3(s: pd.Series) -> float:
    return s.quantile(0.75)


# By variant, input matrix and target; level_share on identity only, share_v and aim on sample only
def summary(per_date: pd.DataFrame) -> pd.DataFrame:
    spread = {}
    for column in ("rho_level", "rho_shape", "concordance", "share_v", "aim"):
        spread[f"{column}_median"] = (column, "median")
        spread[f"{column}_q1"] = (column, _q1)
        spread[f"{column}_q3"] = (column, _q3)
    out = (
        per_date.groupby(list(SUMMARY_KEY), sort=True)
        .agg(
            n_months=("rho_constraint_sum", "size"),
            rho_constraint_sum_mean=("rho_constraint_sum", "mean"),
            rho_level_mean=("rho_level", "mean"),
            rho_shape_mean=("rho_shape", "mean"),
            n_effective_median=("n_effective", "median"),
            months_negative_active_row_sum=("n_active_negative_row_sum", lambda s: int((s > 0).sum())),
            rho_held_max_abs=("rho_held", lambda s: float(s.abs().max())),
            **spread,
        )
        .reset_index()
    )
    # ratio of pooled means, identity only (TARGETS.md section 10)
    out["level_share"] = np.where(
        out["target"] == "identity", out["rho_level_mean"] / out["rho_constraint_sum_mean"], np.nan
    )
    off_sample = out["estimator"] != "sample"
    for column in ("share_v", "aim"):
        for stat in ("median", "q1", "q3"):
            out.loc[off_sample, f"{column}_{stat}"] = np.nan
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


# M1: rho_constraint_sum against the stored rho_constraint, relative to sum |c_i|
def gate_m1(per_date: pd.DataFrame) -> float:
    miss = (per_date["rho_constraint_sum"] - per_date["rho_constraint"]).abs()
    return _gate("M1", per_date, ROW_KEY, miss, per_date["abs_sum"], M1_TOL,
                 "|rho_constraint_sum - rho_constraint|")


# M2: the rebuilt ||D||^2 against the stored d2 on every row (hashes checked in rebuild)
def gate_m2(windows: pd.DataFrame, extension: pd.DataFrame) -> float:
    rows = extension.merge(windows, on=list(WINDOW_KEY), how="left", suffixes=("", "_rebuilt"),
                           validate="many_to_one")
    miss = (rows["d2_rebuilt"] - rows["d2"]).abs()
    return _gate("M2", rows, ROW_KEY, miss, rows["d2"].abs(), M2_TOL, "|rebuilt d2 - d2|")


# M3 on windows: row sums of D - P_V(D), and closed-form share_v against the explicit projection
def gate_m3_projection(rows: pd.DataFrame) -> tuple[float, float]:
    residual = _gate("M3", rows, ROW_KEY, rows["row_sum_residual"], rows["max_abs_g"], M3_ROW_TOL,
                     "max |(D - P_V(D))1|")
    share = _gate("M3", rows, ROW_KEY, (rows["share_v"] - rows["share_explicit"]).abs(),
                  rows["share_explicit"], M3_SHARE_TOL, "|share_v - ||P_V(D)||^2 / ||D||^2|")
    return residual, share


# M3 on the sample rows: aim sqrt(share_v) against the stored cos_theta
def gate_m3_cos(per_date: pd.DataFrame) -> float:
    sample = per_date[per_date["estimator"] == "sample"]
    miss = (sample["aim"] * np.sqrt(sample["share_v"]) - sample["cos_theta"]).abs()
    return _gate("M3", sample, ROW_KEY, miss, 1.0, M3_COS_TOL, "|aim sqrt(share_v) - cos_theta|")


# M5: the mean contributions summed over assets against the mean of rho_constraint_sum
def gate_m5(per_date: pd.DataFrame, by_asset: pd.DataFrame) -> float:
    group = [k for k in ASSET_KEY if k != "asset"]
    total = by_asset.groupby(group, sort=True)["mean_contribution"].sum()
    mean = per_date.groupby(group, sort=True)["rho_constraint_sum"].mean()
    rows = pd.concat({"total": total, "mean": mean}, axis=1).reset_index()
    return _gate("M5", rows, group, (rows["total"] - rows["mean"]).abs(), rows["mean"].abs(), M5_TOL,
                 "|sum of mean contributions - mean rho_constraint_sum|")


def main(out: Path = DERIVED) -> dict:
    out = Path(out)
    per_asset = backtest.read_csv(DERIVED / "backtest_per_asset.csv.gz")
    extension = backtest.read_csv(DERIVED / "extension_per_date.csv")

    row_sums, windows = rebuild(extension)
    t = tables(row_sums, per_asset, extension)
    projected = t["per_date"].merge(windows, on=list(WINDOW_KEY), how="left", validate="many_to_one")
    residual, share = gate_m3_projection(projected)
    m5 = gate_m5(t["per_date"], t["by_asset"])
    maxima = {
        "M1 |rho_constraint_sum - rho_constraint| / sum|c_i|": (gate_m1(t["per_date"]), M1_TOL),
        "M2 |rebuilt d2 - d2| / d2": (gate_m2(windows, extension), M2_TOL),
        "M3 max|(D - P_V(D))1| / max|g_i|": (residual, M3_ROW_TOL),
        "M3 |share_v - explicit| / explicit": (share, M3_SHARE_TOL),
        "M3 |aim sqrt(share_v) - cos_theta|, sample rows": (gate_m3_cos(t["per_date"]), M3_COS_TOL),
        "M5 |sum of mean contributions - mean| / |mean|": (m5, M5_TOL),
    }

    out.mkdir(parents=True, exist_ok=True)
    backtest.write_csv(out / FILES["row_sums"], row_sums, sort_on=ROW_SUMS_KEY, compress=True)
    backtest.write_csv(out / FILES["per_date"], t["per_date"][PER_DATE_COLUMNS], sort_on=ROW_KEY)
    backtest.write_csv(out / FILES["by_asset"], t["by_asset"], sort_on=ASSET_KEY)
    backtest.write_csv(out / FILES["summary"], t["summary"], sort_on=SUMMARY_KEY)

    print(f"{windows[['variant', 'date']].drop_duplicates().shape[0]} window hashes verified, "
          f"{len(t['per_date'])} rows\n")
    for label, (observed, tol) in maxima.items():
        print(f"{label:<54} {observed:.3e}   tol {tol:.0e}")
    centred = t["summary"][t["summary"]["variant"] == "centred"].set_index(list(SUMMARY_KEY))
    print()
    print(centred.astype(float).T.to_string(float_format=lambda x: f"{x:.6g}"))
    print(f"\nwrote {len(FILES)} files to {out}")
    return {"row_sums": row_sums, "windows": windows, "maxima": maxima, **t}


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DERIVED)
