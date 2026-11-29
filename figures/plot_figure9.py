# Figure 9 from data/derived/figure9_grid.csv: mean condition number against p/n

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "derived" / "figure9_grid.csv"
OUT = ROOT / "figures" / "figure9.png"


def main():
    df = pd.read_csv(SOURCE)  # derived-ok: data/derived/figure9_grid.csv
    x = df["p_over_n"]

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(x, df["kappa_sample"], "k:", label=r"$S$")
    ax.plot(x, df["kappa_sigma"], "k--", label=r"$\Sigma$")
    ax.plot(x, df["kappa_shrunk"], "k-", label=r"$S^*$")
    ax.axvline(x[df["is_central"]].iloc[0], color="k", linewidth=0.8)

    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{p}\n{n}" for p, n in zip(df["p"], df["n"])], fontsize=7)
    ax.minorticks_off()
    ax.set_ylim(0, 60)  # literal-ok: the paper's y-range on p. 388
    ax.set_xlabel("p / n")
    ax.set_ylabel("Condition number")
    ax.set_title("Effect of the ratio of variables to observations")
    ax.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(OUT, dpi=200)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
