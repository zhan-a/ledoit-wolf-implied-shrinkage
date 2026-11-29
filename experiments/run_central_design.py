"""Central design vs Table 2, and the Figure-8 grid. Seeded.

Table 2 at p=20, n=40 is the paper's only tabulated simulation result, so the only numeric
comparison; the Figure-8 grid compares against a printed curve.

    python experiments/run_central_design.py [--reps N]     (default 100000, ~30 s)
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from covest.simulation import analytic_prial, prial_stderr, run_replications

DERIVED = Path(__file__).resolve().parents[1] / "data" / "derived"
FIG8 = [(3, 6), (5, 10), (10, 20), (15, 30), (20, 40), (25, 50), (30, 60), (35, 70), (40, 80)]
CENTRAL = (20, 40)

# Table 2, p. 385
TABLE2 = {"risk_s": 0.5372, "se_s": 0.0033, "risk_star": 0.2723, "se_star": 0.0013, "prial": 49.3}

GATE_SEED = 20040
SEED = 4242


def measure(p, n, reps, seed, alpha2=0.5, convention="realized"):
    r = run_replications(p, n, alpha2, reps, seed, convention)
    ls, le = r["losses_sample"], r["losses_shrunk"]
    return {
        "p": p,
        "n": n,
        "reps": reps,
        "seed": seed,
        "risk_s": ls.mean(),
        "se_s": ls.std(ddof=1) / np.sqrt(reps),
        "risk_star": le.mean(),
        "se_star": le.std(ddof=1) / np.sqrt(reps),
        "prial": (1 - le.mean() / ls.mean()) * 100,
        "se_prial": prial_stderr(ls, le),
        "analytic_prial": analytic_prial(p / n, alpha2),
        "mean_rho": r["rho"].mean(),
        "convention": convention,
    }


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(reps):
    DERIVED.mkdir(parents=True, exist_ok=True)

    gate = measure(20, 40, 1000, GATE_SEED)
    big = measure(20, 40, reps, SEED)
    # the population-variance reading, for report/finding-alpha-squared.md
    superseded = measure(20, 40, 1000, GATE_SEED, convention="population")
    superseded_big = measure(20, 40, reps, SEED, convention="population")
    write_csv(DERIVED / "central_design.csv", [gate, big, superseded, superseded_big])

    print(f"CENTRAL DESIGN  p=20, n=40, alpha2=1/2   ({reps} replications, seed {SEED})")
    print(f"  {'':<10} {'paper':>18} {'this repo':>18}   deviation in PAPER SE")
    for key, se, label in [("risk_s", "se_s", "risk S"), ("risk_star", "se_star", "risk S*")]:
        d = (big[key] - TABLE2[key]) / TABLE2[se]
        print(
            f"  {label:<10} {TABLE2[key]:>10.4f} ({TABLE2[se]:.4f}) "
            f"{big[key]:>10.4f} ({big[se]:.4f})   {d:+.2f} SE"
        )
    print(f"  {'PRIAL':<10} {TABLE2['prial']:>10.1f}%{'':>9} {big['prial']:>10.3f}% ({big['se_prial']:.3f})")
    print(f"  analytic asymptote {big['analytic_prial']:.1f}%")
    print()
    print(f"  gate, 1000 reps at seed {GATE_SEED}: "
          f"PRIAL {gate['prial']:.2f}% ({gate['se_prial']:.2f})")
    print()
    print("SUPERSEDED READING  alpha2 as the log-normal's population variance")
    print(f"  1000 reps, seed {GATE_SEED}: risk S {superseded['risk_s']:.4f}  "
          f"risk S* {superseded['risk_star']:.4f}  PRIAL {superseded['prial']:.2f}%")
    print(f"  {reps} reps, seed {SEED}: risk S {superseded_big['risk_s']:.4f}  "
          f"risk S* {superseded_big['risk_star']:.4f}  PRIAL {superseded_big['prial']:.2f}%")

    print()
    print(f"FIGURE-8 GRID  p/n=1/2   ({reps // 5} replications per point)")
    print(f"  {'(p,n)':>8} {'p*n':>6} {'PRIAL':>9} {'SE':>6}   gap to 50%")
    rows = []
    for p, n in FIG8:
        row = measure(p, n, reps // 5, SEED)
        row["p_times_n"] = p * n
        row["is_central"] = (p, n) == CENTRAL
        rows.append(row)
        print(
            f"  {f'({p},{n})':>8} {p*n:>6} {row['prial']:>8.2f}% "
            f"{row['se_prial']:>5.2f}   {row['prial'] - 50:+6.2f}"
        )
    write_csv(DERIVED / "figure8_grid.csv", rows)
    print()
    print("  no tabulated paper value exists at any of these points except (20,40)")
    print(f"  wrote {DERIVED / 'central_design.csv'} and {DERIVED / 'figure8_grid.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=100_000)
    main(ap.parse_args().reps)
