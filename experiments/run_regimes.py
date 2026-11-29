"""Regime labels from the archived market series (TARGETS.md T7.11, rules in 9.9).

Writes data/derived/regimes.csv (the labels and the two trailing standard deviations, not the
market series itself, which is French's) and its sidecar.

    python experiments/run_regimes.py
"""

from pathlib import Path

from covest import backtest, regimes
from covest.data import french

DERIVED = Path(__file__).resolve().parents[1] / "data" / "derived"


def main() -> None:
    archives = french.verify_archives()
    market = french.load_market_excess()
    frame = regimes.label(market)

    if not regimes.partition_holds(frame):
        raise SystemExit("regime masks do not partition the labelled months (T7.11)")

    out = frame.drop(columns=["mkt_excess"]).reset_index()
    out["date"] = out["date"].astype(str)
    backtest.write_csv(DERIVED / "regimes.csv", out, sort_on=("date",))

    payload = regimes.provenance(frame)
    payload["vintage_sha256"] = dict(sorted(archives.items()))
    payload["first_labelled_month"] = str(frame[frame["labelled"]].index[0])
    payload["last_labelled_month"] = str(frame[frame["labelled"]].index[-1])
    backtest.write_json(DERIVED / "regimes.sidecar.json", payload)

    print(f"c5 = {frame.attrs['c5']:.6f} from {frame.attrs['n_ref']} archived months")
    print(regimes.summary(frame).to_string(index=False))
    print(f"wrote {DERIVED / 'regimes.csv'}")


if __name__ == "__main__":
    main()
