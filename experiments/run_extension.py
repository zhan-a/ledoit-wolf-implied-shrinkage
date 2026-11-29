"""The Jagannathan-Ma extension (TARGETS.md T8, algebra in report/algebra.md section 2).

Reads the stored per-date and per-asset tables and re-solves nothing: it uses the multipliers
T7.9 persisted, and checks each window hash against a rebuilt window, so the S in the projection is
the one the QP solved.

    python experiments/run_extension.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from covest import backtest, estimators, implied
from covest.data import french

DERIVED = Path(__file__).resolve().parents[1] / "data" / "derived"
TARGETS = ("identity", "const_corr")


def build_targets(X: np.ndarray) -> dict:
    S = estimators.sample_cov(X)
    F, _ = estimators.const_corr_target(X)
    return {"identity": np.eye(S.shape[0]) * np.trace(S) / S.shape[0], "const_corr": F}


def main() -> None:
    french.verify_archives()
    industries = french.load_49_industries()
    rf = french.load_rf()
    panel = industries.loc[french.coverage(industries)["first_full_month"] :]

    per_date = backtest.read_csv(DERIVED / "backtest_per_date.csv")
    per_asset = backtest.read_csv(DERIVED / "backtest_per_asset.csv.gz")
    long_only = per_date[per_date["constraint"] == "long_only"]

    rows = []
    checked = 0
    for (variant, date), group in per_asset.groupby(["variant", "date"], sort=True):
        t = pd.Period(date, freq="M")
        pos = panel.index.get_loc(t)
        cols = backtest.admissible(panel, rf, t)
        X = backtest.build_window(panel.iloc[pos - backtest.WINDOW : pos][cols], rf, variant)

        digest = window_of = backtest.window_hash(X)
        expected = long_only[(long_only["variant"] == variant) & (long_only["date"] == date)]
        if not (expected["window_sha256"] == window_of).all():
            raise SystemExit(f"{variant} {date}: rebuilt window does not match the persisted hash")
        checked += 1

        S = estimators.sample_cov(X)
        targets = build_targets(X)
        for name, block in group.groupby("estimator", sort=True):
            block = block.set_index("asset").reindex(cols)
            lam = block["lam"].to_numpy(dtype=float)
            w = block["w"].to_numpy(dtype=float)
            Sigma_hat, intensity, _ = backtest.estimate(name, X)
            # delta = 0: no weight cap, so the note's delta terms vanish
            # (Jagannathan, Ma and Zhang 2019, p. 8)
            Sigma_tilde = implied.implied_covariance(
                Sigma_hat, lam, implied.active_set(w), w, np.zeros(len(cols))
            )
            for which in TARGETS:
                r = implied.implied_intensities(Sigma_tilde, Sigma_hat, S, targets[which])
                rows.append(
                    {
                        "universe": backtest.UNIVERSE, "variant": variant, "estimator": name,
                        "constraint": "long_only", "date": date, "target": which,
                        "n_active": int(implied.active_set(w).sum()),
                        "explicit_intensity": intensity,
                        "window_sha256": digest,
                        **{k: r[k] for k in (
                            "rho_input", "rho_constraint", "rho_total", "rho_marginal",
                            "residual_input", "residual_total", "cos_theta", "d2",
                        )},
                    }
                )

    frame = pd.DataFrame(rows)
    key = ("universe", "variant", "estimator", "constraint", "date", "target")
    backtest.write_csv(DERIVED / "extension_per_date.csv", frame, sort_on=key)

    summary = (
        frame.groupby(["variant", "estimator", "target"], sort=True)
        .agg(
            n_months=("rho_constraint", "size"),
            rho_constraint_median=("rho_constraint", "median"),
            rho_constraint_q1=("rho_constraint", lambda s: s.quantile(0.25)),
            rho_constraint_q3=("rho_constraint", lambda s: s.quantile(0.75)),
            rho_input_median=("rho_input", "median"),
            rho_total_median=("rho_total", "median"),
            residual_total_median=("residual_total", "median"),
            outside_unit_interval=("rho_total", lambda s: int(((s < 0) | (s > 1)).sum())),
            n_active_median=("n_active", "median"),
        )
        .reset_index()
    )
    backtest.write_csv(DERIVED / "extension_summary.csv", summary,
                       sort_on=("variant", "estimator", "target"))

    print(f"{checked} window hashes verified against the persisted values; nothing re-solved\n")
    print(summary[summary["variant"] == "centred"].to_string(index=False))
    identity = frame[(frame["variant"] == "centred") & (frame["target"] == "identity")]
    print(f"\ndecomposition max error: "
          f"{(identity['rho_total'] - identity['rho_input'] - identity['rho_constraint']).abs().max():.2e}")
    print(f"wrote 2 files to {DERIVED}")


if __name__ == "__main__":
    main()
