"""The rolling backtest (TARGETS.md T7, mechanics in section 9). INFRASTRUCTURE, labelled as such.

The span is computed from french.coverage() (C4). Both centring variants run the same admitted
months.

    python experiments/run_backtest.py
"""

from pathlib import Path

import pandas as pd

from covest import backtest
from covest.data import french

DERIVED = Path(__file__).resolve().parents[1] / "data" / "derived"


def main() -> None:
    archives = french.verify_archives()
    industries = french.load_49_industries()
    rf = french.load_rf()

    start = french.coverage(industries)["first_full_month"]  # C4
    panel = industries.loc[start:]

    results = {v: backtest.run_backtest(panel, rf, variant=v) for v in backtest.VARIANTS}
    per_date = pd.concat([r["per_date"] for r in results.values()], ignore_index=True)
    per_asset = pd.concat([r["per_asset"] for r in results.values()], ignore_index=True)
    skipped = pd.concat([r["skipped"] for r in results.values()], ignore_index=True)

    backtest.write_csv(DERIVED / "backtest_per_date.csv", per_date)
    backtest.write_csv(DERIVED / "backtest_per_asset.csv.gz", per_asset,
                       sort_on=(*backtest.KEY, "asset"), compress=True)
    backtest.write_csv(DERIVED / "backtest_skipped.csv", skipped, sort_on=("date",))

    table = backtest.metrics(per_date)
    backtest.write_csv(DERIVED / "backtest_metrics.csv", table,
                       sort_on=("universe", "variant", "estimator", "constraint"))

    payload = backtest.sidecar(results["centred"], "both", archives)
    payload["window_start_month"] = str(start)
    payload["variants"] = list(backtest.VARIANTS)
    backtest.write_json(DERIVED / "backtest.sidecar.json", payload)

    print(backtest.INFRASTRUCTURE)
    print(f"\nspan {per_date['date'].min()} to {per_date['date'].max()}, "
          f"{per_date['date'].nunique()} months, p_t = {sorted(per_date['p_t'].unique())}, "
          f"{len(skipped)} skipped")
    cols = ["variant", "estimator", "constraint", "sd_ann_excess", "sharpe_ann",
            "turnover_mean", "gross_leverage_max", "intensity_mean"]
    print(table[cols].to_string(index=False))
    print(f"\nwrote 5 files to {DERIVED}")


if __name__ == "__main__":
    main()
