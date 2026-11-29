# Figure 8 from data/derived/figure8_grid.csv: PRIAL of S* against p*n, with the asymptote

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "derived" / "figure8_grid.csv"
OUT = ROOT / "figures" / "figure8.png"


def main():
    df = pd.read_csv(SOURCE)  # derived-ok: data/derived/figure8_grid.csv
    x = df["p"]

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(x, df["prial"], "k-", label=r"$S^*$, simulated")
    ax.plot(x, df["analytic_prial"], "k:", label="asymptotic PRIAL")
    ax.axvline(x[df["is_central"]].iloc[0], color="k", linewidth=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{p}\n{n}" for p, n in zip(df["p"], df["n"])], fontsize=8)
    ax.set_ylim(0, 100)  # literal-ok: PRIAL is a percentage, axis as on p. 387
    ax.set_yticks(range(0, 101, 10))
    ax.set_xlabel("p × n  (p above, n below)")
    ax.set_ylabel("PRIAL (%)")
    ax.set_title("Effect of the product of variables by observations")
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(OUT, dpi=200)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
