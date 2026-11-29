"""Regime-conditioned metrics and the one permitted sensitivity table (TARGETS.md T7.11, 9.7).

Reads only stored files from data/derived/: no backtest run, no French archives. Run after
run_regimes.py and run_backtest.py.

    python experiments/run_report.py
"""

from pathlib import Path

from covest import backtest, report

DERIVED = Path(__file__).resolve().parents[1] / "data" / "derived"


def main() -> None:
    per_date = backtest.read_csv(DERIVED / "backtest_per_date.csv")
    metrics = backtest.read_csv(DERIVED / "backtest_metrics.csv")
    labels = backtest.read_csv(DERIVED / "regimes.csv").set_index("date")

    by_regime = report.metrics_by_regime(per_date, labels)
    backtest.write_csv(DERIVED / "backtest_regime_metrics.csv", by_regime,
                       sort_on=(*report.GROUP, "subset"))

    comparison = report.comparison_table(metrics)
    backtest.write_csv(DERIVED / "backtest_comparison.csv", comparison,
                       sort_on=("universe", "estimator", "constraint"))

    print(backtest.INFRASTRUCTURE + "\n")
    shown = by_regime[by_regime["variant"] == "centred"]
    cols = ["estimator", "constraint", "subset", "n_months", "comparison_admissible",
            "mean_excess_monthly", "se_mean_excess_monthly", "sd_ann_excess"]
    print(shown[cols].to_string(index=False))
    print(f"\nsubsets carrying no comparison: "
          f"{sorted(set(by_regime[~by_regime['comparison_admissible']]['subset']))}")
    print(f"wrote 2 files to {DERIVED}")


if __name__ == "__main__":
    main()
