"""Figure 9 condition-number grid and the fixed-Sigma check on Table 2. Seeded.

    python experiments/run_figure9.py [--reps N] [--check-reps N]     (defaults 1000, 20000; ~20 s)
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from covest.estimators import lw_identity, sample_cov
from covest.simulation import draw_covariance, loss, run_replications, simulate_condition_grid

DERIVED = Path(__file__).resolve().parents[1] / "data" / "derived"
FIG9 = [(4, 200), (5, 160), (8, 100), (10, 80), (16, 50), (20, 40), (25, 32),
        (32, 25), (40, 20), (50, 16), (80, 10), (100, 8), (160, 5), (200, 4)]
CENTRAL = (20, 40)
SEED = 20040
N_FIXED = 5

# approximate, read by eye from p. 388 (T3)
T3_EYE = {"shrunk_first": 9, "shrunk_min": 3, "shrunk_last": 22, "sigma_first": 10, "sigma_last": 42}


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def figure9(reps):
    rows = simulate_condition_grid(FIG9, n_reps=reps, seed=SEED)
    for r in rows:
        r["is_central"] = (r["p"], r["n"]) == CENTRAL
        r["reps"] = reps
        r["seed"] = SEED
    write_csv(DERIVED / "figure9_grid.csv", rows)

    print(f"FIGURE 9  mean condition number, {reps} replications, seed {SEED}")
    print(f"  {'p/n':>8} {'Sigma':>10} {'med':>6} {'S':>10} {'med':>6} {'S*':>6} {'SE':>5}")
    for r in rows:
        print(
            f"  {r['p']:>3}/{r['n']:<4} {r['kappa_sigma']:>10.4g} {r['median_kappa_sigma']:>6.1f} "
            f"{r['kappa_sample']:>10.4g} {r['median_kappa_sample']:>6.1f} "
            f"{r['kappa_shrunk']:>6.2f} {r['se_kappa_shrunk']:>5.2f}"
        )
    shrunk = [r["kappa_shrunk"] for r in rows]
    k = int(np.argmin(shrunk))
    print()
    print("  against T3, read by eye from p. 388")
    print(f"    S* at {FIG9[0][0]}/{FIG9[0][1]}      {shrunk[0]:>6.2f}   paper ~{T3_EYE['shrunk_first']}")
    print(f"    S* minimum      {shrunk[k]:>6.2f}   paper ~{T3_EYE['shrunk_min']}   (at {FIG9[k][0]}/{FIG9[k][1]})")
    print(f"    S* at {FIG9[-1][0]}/{FIG9[-1][1]}      {shrunk[-1]:>6.2f}   paper ~{T3_EYE['shrunk_last']}")
    print(f"    Sigma at {FIG9[-1][0]}/{FIG9[-1][1]}   {rows[-1]['kappa_sigma']:>6.2f}   paper ~{T3_EYE['sigma_last']}")


# Table 2's design with Sigma held fixed across replications, against redrawn each time
def fixed_sigma_check(reps, p=20, n=40, alpha2=0.5):
    rows = []
    for i in range(N_FIXED):
        rng = np.random.default_rng([SEED, 9, i])
        lam = np.diag(draw_covariance(p, alpha2, rng))
        Sigma = np.diag(lam)
        ls = np.empty(reps)
        le = np.empty(reps)
        for r in range(reps):
            X = rng.standard_normal((n, p)) * np.sqrt(lam)
            ls[r] = loss(sample_cov(X), Sigma)
            le[r] = loss(lw_identity(X)[0], Sigma)
        rows.append(summary(f"fixed_{i}", lam.max() / lam.min(), ls, le, reps))

    rep = run_replications(p, n, alpha2, reps, SEED)
    rows.append(summary("redrawn", float("nan"), rep["losses_sample"], rep["losses_shrunk"], reps))
    write_csv(DERIVED / "fixed_sigma_check.csv", rows)

    print()
    print(f"FIXED vs REDRAWN Sigma  p={p}, n={n}, alpha2={alpha2}, {reps} replications each")
    print(f"  {'Sigma':<9} {'kappa':>7} {'risk S':>8} {'risk S*':>8} {'PRIAL':>7}")
    for r in rows:
        print(
            f"  {r['sigma']:<9} {r['kappa_sigma']:>7.1f} {r['risk_s']:>8.4f} "
            f"{r['risk_shrunk']:>8.4f} {r['prial']:>6.2f}%"
        )
    print(f"  closed-form risk S for any Sigma with mu=1, alpha2={alpha2}: {(p + alpha2 + 1) / n:.4f}")


def summary(label, kappa, ls, le, reps):
    return {
        "sigma": label,
        "kappa_sigma": kappa,
        "risk_s": float(np.mean(ls)),
        "risk_shrunk": float(np.mean(le)),
        "prial": float((1 - np.mean(le) / np.mean(ls)) * 100),
        "reps": reps,
        "seed": SEED,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--check-reps", type=int, default=20_000)
    args = ap.parse_args()
    DERIVED.mkdir(parents=True, exist_ok=True)
    figure9(args.reps)
    fixed_sigma_check(args.check_reps)
    print(f"\n  wrote figure9_grid.csv and fixed_sigma_check.csv to {DERIVED}")
