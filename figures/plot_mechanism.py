from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PER_DATE = ROOT / "data" / "derived" / "mechanism_per_date.csv"
BY_ASSET = ROOT / "data" / "derived" / "mechanism_by_asset.csv"
OUT = ROOT / "figures" / "mechanism.png"


# The headline row (M8): centred, sample covariance, identity target
def headline(df):
    return df[(df["variant"] == "centred") & (df["estimator"] == "sample") & (df["target"] == "identity")]


def main():
    per_date = headline(pd.read_csv(PER_DATE))  # derived-ok: data/derived/mechanism_per_date.csv
    by_asset = headline(pd.read_csv(BY_ASSET))  # derived-ok: data/derived/mechanism_by_asset.csv
    months = pd.PeriodIndex(per_date["date"], freq="M").to_timestamp()
    bars = by_asset.sort_values("mean_contribution")

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(6.5, 10), height_ratios=(1, 2))

    ax_a.plot(months, per_date["rho_level"], color="k", linewidth=0.9,
              label=r"$\rho_{\mathrm{level}}$, uniform part")
    ax_a.plot(months, per_date["rho_shape"], color="0.6", linewidth=0.9,
              label=r"$\rho_{\mathrm{shape}}$, remainder")
    ax_a.axhline(0, color="k", linewidth=0.5)
    ax_a.set_ylabel("coefficient on the line to the identity")
    ax_a.set_title("(a) The constraint's coefficient, split per month", fontsize=10)
    ax_a.legend(loc="upper right", fontsize=8, frameon=False)

    ax_b.barh(bars["asset"], bars["mean_contribution"], color="0.3", height=0.7)
    ax_b.axvline(0, color="k", linewidth=0.5)
    ax_b.tick_params(axis="y", labelsize=6.5)
    ax_b.margins(y=0.01)
    ax_b.set_xlabel(r"mean contribution to $\rho_{\mathrm{constraint}}$ over all months")
    ax_b.set_title("(b) By industry", fontsize=10)

    for ax in (ax_a, ax_b):
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT, dpi=200)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
