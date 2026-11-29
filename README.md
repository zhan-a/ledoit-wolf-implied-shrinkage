# ledoit-wolf-implied-shrinkage

![CI](https://github.com/zhan-a/ledoit-wolf-implied-shrinkage/actions/workflows/ci.yml/badge.svg)

A reproduction of the linear covariance-shrinkage estimator of Ledoit and Wolf (2004), and an extension: a measurement of the covariance adjustment that a long-only portfolio constraint performs implicitly (Jagannathan and Ma, 2003), expressed in the paper's shrinkage units.

> Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis* 88(2), 365-411. doi:10.1016/S0047-259X(03)00096-4

`pytest -q` runs the test suite (329 tests).

## Overview

The estimator S* of the paper's equation (14) is written in numpy following the paper's formulas. Scikit-learn appears in the tests as a control of correctness. The paper's Monte Carlo test (section 4) is rerun, producing Table 2 at p = 20 and n = 40, Figure 8 (PRIAL) and Figure 9 (condition numbers against p/n). Only Table 2 has numerical values, so it is compared numerically; the figures are compared visually.

The measurement is made at each rebalance of a long-only minimum-variance portfolio on 49 industry portfolios. The multipliers λ of the binding no-short constraints define the implied covariance Σ̃ = Σ̂ − (λ1ᵗ + 1λᵗ), with Σ̂ the input covariance matrix and 1 the vector of ones. That adjustment is resolved onto the line from the sample covariance toward a shrinkage target, for two targets, with a projection coefficient and an off-line residual for each. The adjustment is Jagannathan and Ma's result; its direction and size are what this repository measures. A second step splits the coefficient over the industries and separates the part that leaves every fully invested minimum-variance portfolio unchanged.

## Results

### Reproduction

**Table 2**, the central design (p = 20, n = 40). Parentheses are Monte-Carlo standard errors.

| | paper, Table 2 (p. 385) | this repository, 1,000 replications | this repository, 100,000 replications |
|---|---|---|---|
| risk of S | 0.5372 (0.0033) | 0.5424 (0.0035) | 0.5371 (0.0003) |
| risk of S* | 0.2723 (0.0013) | 0.2700 (0.0012) | 0.2710 (0.0001) |
| PRIAL | 49.3% | 50.22% (0.33) | 49.54% (0.03) |
| analytic asymptote | 50% | 50% | 50% |

- Data: `data/derived/central_design.csv`
- Code: [experiments/run_central_design.py](experiments/run_central_design.py)

**An error, found and fixed.** The first implementation read α² as the population variance of the
log-normal the eigenvalues are drawn from. The paper defines it on p. 368 as the realized
dispersion ‖Σ − μI‖². The first reading gave PRIAL 54.99% at 1,000 replications; the corrected one
gives 50.22%. Account: [report/finding-alpha-squared.md](report/finding-alpha-squared.md).

**Figure 8**, PRIAL of S*, 20,000 replications per point.

![Figure 8](figures/figure8.png)

At (3, 6) the value is 27.09 ± 0.36, where the printed curve starts near 30%; the gap is
unresolved.

- Data: `data/derived/figure8_grid.csv`
- Code: [experiments/run_central_design.py](experiments/run_central_design.py)
- Plot code: [figures/plot_figure8.py](figures/plot_figure8.py)

**Figure 9**, mean condition number over 1,000 replications, p·n = 800, α² = 1/2.

![Figure 9](figures/figure9.png)

S* gives 8.65 at p/n = 4/200, a minimum of 2.96 at 50/16 and 22.61 at 200/4, against about 9, 3
and 22 read from the paper's figure. At small p a few draws with a near-zero eigenvalue carry the
mean condition numbers of Σ and S (medians 7.4 and 8.0 at 4/200), and the test records that part
as an expected failure.

- Data: `data/derived/figure9_grid.csv`
- Code: [experiments/run_figure9.py](experiments/run_figure9.py)
- Plot code: [figures/plot_figure9.py](figures/plot_figure9.py)

### Extension: the shrinkage implied by the long-only constraint

At each of 565 monthly rebalances (49 industries, 120-month centred windows) the implied
covariance Σ̃ is projected onto the line from the sample covariance S toward a target T. ρ_input
is the estimator's own shrinkage along that line, ρ_constraint is what the constraint adds,
ρ_total is their sum, and the residual is the share of the move Σ̃ − S that lies off the line.
The estimators are the sample covariance, Ledoit-Wolf toward the identity, Oracle Approximating
Shrinkage (OAS, Chen et al. 2010) and Ledoit-Wolf toward the constant correlation (Ledoit and Wolf
2004b).
Tables give the median [interquartile range]. A row is **off-target** where the estimator's own
target differs from the one it is measured against. INFRASTRUCTURE: the portfolio exercise runs on
free data and excludes transaction costs.

**Identity target**

| input matrix | ρ_input, median | ρ_constraint, median [IQR] | uniform share of its mean | remainder, median | residual of Σ̃ − S, median | |
|---|---|---|---|---|---|---|
| sample covariance | 0.000 | 0.189 [0.171, 0.224] | 0.838 | 0.030 | 0.123 | the anchor |
| Ledoit-Wolf identity | 0.068 | 0.169 [0.143, 0.201] | 0.823 | 0.029 | 0.079 | |
| OAS | 0.031 | 0.178 [0.155, 0.208] | 0.830 | 0.029 | 0.096 | |
| constant correlation | 0.013 | 0.197 [0.161, 0.241] | not read | not read | 0.138 | **off-target** |

The estimators' own intensities contain a uniform part as well: their remainders have medians of
0.0122 (Ledoit-Wolf) and 0.0075 (OAS), and the constraint's remainder is compared with those.

**Constant-correlation target**

| input matrix | ρ_input, median | ρ_constraint, median [IQR] | residual of Σ̃ − S, median | months with ρ_total outside [0, 1] | |
|---|---|---|---|---|---|
| sample covariance | 0.000 | 0.066 [0.034, 0.105] | 0.989 | 18 | the anchor |
| constant correlation | 0.270 | -0.009 [-0.037, 0.049] | 0.848 | 0 | |
| Ledoit-Wolf identity | 0.033 | 0.066 [0.030, 0.097] | 0.980 | 12 | **off-target** |
| OAS | 0.016 | 0.067 [0.031, 0.102] | 0.982 | 12 | **off-target** |

- Data: `data/derived/extension_summary.csv`, `data/derived/mechanism_summary.csv`
- Code: [experiments/run_extension.py](experiments/run_extension.py),
  [experiments/run_mechanism.py](experiments/run_mechanism.py)

Against the identity the constraint's median coefficient is 0.169 to 0.189 on the on-target rows,
and 82% to 84% of its mean is a uniform shift that lowers every variance and covariance by
the same amount and leaves every fully invested minimum-variance portfolio unchanged; the
remainder has a median of 0.029 to 0.030, and 8% to 12% of the move lies off the line. Against the
constant correlation 85% to 99% of the move lies off the line, and on that estimator's own row the
constraint adds -0.009 to the estimator's 0.270. The median number of binding constraints per
rebalance is 39 to 42 of 49.

With uncentred windows, the one pre-registered sensitivity, the identity coefficients are 0.190,
0.165 and 0.177 for the sample, Ledoit-Wolf and OAS rows, with uniform shares of 0.84, 0.83 and
0.83 and remainders of 0.030, 0.029 and 0.029.

### Extension: where the coefficient comes from

![The uniform part and the remainder of the coefficient, and each industry's contribution](figures/mechanism.png)

Panel (a): the uniform part and the remainder of the coefficient against the identity, month by
month, on the sample-covariance row. Panel (b): each industry's mean contribution on the same row.
INFRASTRUCTURE: built on the backtest's multipliers, free data, no transaction costs.

- Data: `data/derived/mechanism_per_date.csv`, `data/derived/mechanism_by_asset.csv`,
  `data/derived/mechanism_own_summary.csv`
- Code: [experiments/run_mechanism.py](experiments/run_mechanism.py),
  [experiments/run_mechanism_own.py](experiments/run_mechanism_own.py)
- Plot code: [figures/plot_mechanism.py](figures/plot_mechanism.py)
- Notes: [report/mechanism.md](report/mechanism.md), [report/algebra.md](report/algebra.md)

The coefficient is the sum over industries of cᵢ = 2λᵢgᵢ/(p‖D‖²), with p = 49, gᵢ the i-th row
sum of S − T and D = T − S.

**The uniform part.** The constraint's move −(λ1ᵗ + 1λᵗ) splits into a uniform part −2λ̄·11ᵗ,
with λ̄ the mean multiplier, and a remainder. The uniform part leaves every fully invested
minimum-variance portfolio unchanged. Against the identity it carries 84% of the coefficient's
mean on the sample-covariance row and 82% and 83% on the Ledoit-Wolf and OAS rows.

**The same split on the estimators.** The identity direction mI − S, with m the average sample
variance, is itself mostly a uniform shift (median share 0.785), so an estimator that shrinks
toward the identity splits the same way: the uniform part is 79% of the mean intensity for
Ledoit-Wolf and 78% for OAS. This comparison was specified after the first results were known
(TARGETS.md section 10.1).

| | constraint, whole | estimator, whole | ratio | constraint, remainder | estimator, remainder | ratio |
|---|---|---|---|---|---|---|
| Ledoit-Wolf identity | 0.169 | 0.068 | 2.5 | 0.029 | 0.0122 | 2.3 |
| OAS | 0.178 | 0.031 | 5.8 | 0.029 | 0.0075 | 3.8 |

Medians over the 565 months and the ratio of the two medians. By ratio of medians the constraint's
coefficient is 2.5 and 5.8 times the estimator's own on whole coefficients, most of which on
either side is the uniform shift that leaves every fully invested minimum-variance portfolio
unchanged, and 2.3 and 3.8 times on remainders (2.5 and 5.0 at the median month), the constraint's
remainder having a median of 0.029 on both rows. The constraint's remainder exceeds the
estimator's own in 482 and 556 of the 565 months.

**Why the identity line fits.** Every move of Jagannathan and Ma's form lies in the subspace of
matrices a1ᵗ + 1aᵗ. That subspace holds 94% of the identity direction, and the move points along
it (median cosine 0.961). It holds three quarters of the constant-correlation direction as well
(median share 0.757), but there the multipliers point almost perpendicular to it (median cosine
0.128).

**Which industries.** The coefficient is spread thinly: a typical month's contributions are as
concentrated as 25 equal ones. Construction, steel works, real estate and computer software
contribute most on the sample-covariance row; utilities, precious metals and food products least.

With uncentred windows the uniform share on the sample-covariance row is 0.841, and the ratios of
medians are 2.6 and 5.8 on whole coefficients and 2.6 and 4.1 on remainders (2.6 and 5.4 at the
median month).

**Related work.** Jagannathan and Ma (2003), Ledoit and Wolf (2017), Pantaleo et al. (2011), Zhao,
Ledoit and Jiang (2023), DeMiguel et al. (2009) and Roncalli (2010). The adjustment, its weakening
against good estimators, and the equivalence between norm constraints and shrinkage toward a named
target are published results. Added here are the coefficient and residual on a named direction,
for two directions, and the account of the coefficient asset by asset.

## Data and code availability

- **Data.** Three files from Kenneth French's Data Library, in the monthly CSV archives: 49
  Industry Portfolios, 100 Portfolios formed on size and book-to-market, and Fama/French 3
  Factors. The results use the vintage downloaded on 2026-09-24, created from the 202607 CRSP
  database. Its SHA-256 hashes are in [data/vintage/README.md](data/vintage/README.md).
- **Access.** The files are free to download and are not redistributed here. The loader takes them
  from the directory named by `COVEST_FRENCH_DIR`, then from `data/vintage/`, and otherwise
  downloads them from French's library. It verifies the hashes before reading and stops on a
  different vintage unless `COVEST_ACCEPT_NEW_VINTAGE=1` is set.
- **Later vintages.** French revises the library every month, so a new download gives slightly
  different numbers. A download of 2026-10-26 is measured in
  [data/vintage/README.md](data/vintage/README.md).
- **Sample.** All 49 industries are available from 1969-07. With a 120-month window the evaluation
  span is 1979-07 to 2026-07, 565 monthly rebalances.
- **Code and outputs.** Every CSV under `data/derived/` is written by a script in `experiments/`
  (see "Programs and outputs") and described in [data/derived/README.md](data/derived/README.md).

## Computational requirements

Python 3.13. Every package is pinned in `requirements-lock.txt`.

```
pip install -r requirements-lock.txt
pip install -e . --no-deps
```

## Instructions

```
# optional: use a directory that already holds the French archives
# (otherwise data/vintage/ is used, or the first script that needs them downloads them)
# export COVEST_FRENCH_DIR=/path/to/the/archives

# expected with the archives, on darwin/arm64: 328 passed, 1 xfailed
# expected without the archives: 296 passed, 32 skipped, 1 xfailed
pytest -q

python tools/check_plotting.py src experiments tools figures
python tools/check_centring.py src/covest
python tools/check_no_ranking.py tests
python tools/check_chars.py

# run in this order: each of the last four reads what earlier ones write
python experiments/run_central_design.py && python experiments/run_figure9.py
python experiments/run_regimes.py && python experiments/run_backtest.py
python experiments/run_report.py && python experiments/run_extension.py
python experiments/run_mechanism.py && python experiments/run_mechanism_own.py
for s in figures/plot_*.py; do python "$s"; done

# prints nothing on darwin/arm64, the platform that wrote the files in data/derived
git status --short data/derived
```

The suite collects 329 tests; the one expected failure is the Figure 9 miss. The CSVs in
`data/derived/` are read with `covest.backtest.read_csv` (pandas `float_precision="round_trip"`);
the default parser is lossy at the 17th significant digit.

## Programs and outputs

| Script | Writes | Exhibit |
|---|---|---|
| `experiments/run_central_design.py` | `central_design.csv`, `figure8_grid.csv` | Table 2 comparison; Figure 8 |
| `experiments/run_figure9.py` | `figure9_grid.csv`, `fixed_sigma_check.csv` | Figure 9; the fixed-Σ check |
| `experiments/run_regimes.py` | `regimes.csv`, `regimes.sidecar.json` | regime labels |
| `experiments/run_backtest.py` | `backtest_per_date.csv`, `backtest_per_asset.csv.gz`, `backtest_metrics.csv`, `backtest_skipped.csv`, `backtest.sidecar.json` | portfolio metrics; the multipliers |
| `experiments/run_report.py` | `backtest_regime_metrics.csv`, `backtest_comparison.csv` | regime subsets; centred against uncentred |
| `experiments/run_extension.py` | `extension_per_date.csv`, `extension_summary.csv` | the two extension tables |
| `experiments/run_mechanism.py` | `mechanism_row_sums.csv.gz`, `mechanism_per_date.csv`, `mechanism_by_asset.csv`, `mechanism_summary.csv` | the coefficient by industry; the uniform part; reach and aim |
| `experiments/run_mechanism_own.py` | `mechanism_own_per_date.csv`, `mechanism_own_summary.csv` | the same split on the estimators' own shrinkage |
| `figures/plot_figure8.py`, `figures/plot_figure9.py`, `figures/plot_mechanism.py` | `figures/figure8.png`, `figures/figure9.png`, `figures/mechanism.png` | the three figures |

All outputs are under `data/derived/` unless stated.

## Repository layout

```
src/covest/
  estimators.py   sample_cov, lw_scalars, lw_identity, const_corr_target, lw_const_corr, oas
  simulation.py   norm, loss, PRIAL, analytic asymptote, the DGP, the replication harnesses
  optimize.py     closed-form GMV, long-only QP with its multipliers, an independent solver
  implied.py      Jagannathan-Ma Sigma-tilde, the intensities and residuals; uncapped case only
  mechanism.py    the coefficient by asset: contributions, the uniform part, reach and aim
  backtest.py     rolling engine, window builder and hash, metrics, serialisation
  regimes.py      market-series regime labels
  report.py       regime join and the one sensitivity table
  data/french.py  the vintage loader
tests/            the suite, including the checkers' own tests; oracles named in each module
  reference/      the vendored covCor.py, its LICENSE and NOTICE.md
experiments/      the eight scripts above
figures/          the three plotting scripts and their PNGs
data/vintage/     README.md: the recorded vintage's hashes and how to obtain the files;
                  download-2026-10-26.json, a later download measured
data/derived/     every output CSV, and a README.md that says what each file is
report/           algebra.md, mechanism.md, finding-alpha-squared.md
tools/            check_plotting, check_centring, check_no_ranking, check_chars (CI gates);
                  compare_vintages
```

## Scope

The estimators are reported side by side: a static gate fails any test that orders one metric
against another. The portfolio exercise runs on free data and excludes transaction costs. Its
coefficients, their uniform parts and their remainders describe covariance matrices at each
rebalance. Outside the scope are the paper's three comparison estimators (empirical Bayes,
Stein-Haff, minimax), nonlinear shrinkage and return forecasting. The Jagannathan-Ma formula is
applied to uncapped portfolios only: under an upper weight bound it needs the fourth term of the
erratum (Jagannathan, Ma and Zhang 2019), and the code raises an error for that case (TARGETS.md
T8.4).

## Documentation

- [TARGETS.md](TARGETS.md): the targets, the acceptance criteria, the measured facts, and the
  errors found and corrected.
- [report/algebra.md](report/algebra.md): the algebra of the measurement and of its
  decomposition.
- [report/mechanism.md](report/mechanism.md): the note on where the coefficient comes from.
- [report/finding-alpha-squared.md](report/finding-alpha-squared.md): the account of the two
  readings of α².
- [data/derived/README.md](data/derived/README.md) and
  [data/vintage/README.md](data/vintage/README.md): what each table is, and the recorded
  vintage of the inputs.

## References

- Chen, Y., Wiesel, A., Eldar, Y. C. and Hero, A. O. (2010). Shrinkage algorithms for MMSE
  covariance estimation. *IEEE Transactions on Signal Processing* 58(10), 5016-5029.
- DeMiguel, V., Garlappi, L., Nogales, F. J. and Uppal, R. (2009). A generalized approach to
  portfolio optimization: improving performance by constraining portfolio norms. *Management
  Science* 55(5), 798-812.
- Jagannathan, R. and Ma, T. (2003). Risk reduction in large portfolios: why imposing the wrong
  constraints helps. *Journal of Finance* 58(4), 1651-1683.
- Jagannathan, R., Ma, T. and Zhang, J. (2019). A note on "Risk reduction in large portfolios: why
  imposing the wrong constraints helps". *Journal of Finance* 74(5), 2689-2696.
- Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance
  matrices. *Journal of Multivariate Analysis* 88(2), 365-411.
- Ledoit, O. and Wolf, M. (2004b). Honey, I shrunk the sample covariance matrix. *Journal of
  Portfolio Management* 30(4), 110-119.
- Ledoit, O. and Wolf, M. (2017). Nonlinear shrinkage of the covariance matrix for portfolio
  selection: Markowitz meets Goldilocks. *Review of Financial Studies* 30(12), 4349-4388.
- Pantaleo, E., Tumminello, M., Lillo, F. and Mantegna, R. N. (2011). When do improved covariance
  matrix estimators enhance portfolio optimization? An empirical comparative study of nine
  estimators. *Quantitative Finance* 11(7), 1067-1080.
- Roncalli, T. (2010). Understanding the impact of weights constraints in portfolio theory.
  Working paper.
- Zhao, Z., Ledoit, O. and Jiang, H. (2023). Risk reduction and efficiency increase in large
  portfolios: gross-exposure constraints and shrinkage of the covariance matrix. *Journal of
  Financial Econometrics* 21(1), 73-105.

## Licence

- The code, tests, experiment scripts and documents, including `report/`, are released under the
  MIT licence ([LICENSE](LICENSE)).
- The files of Kenneth French's Data Library are not covered by that licence and are not
  redistributed. Their SHA-256 hashes are recorded for verification of the vintage.
- `tests/reference/covCor.py` is third-party code under the BSD 2-clause licence, Copyright (c)
  2014-2021, Olivier Ledoit and Michael Wolf. Its provenance and the licence notices of its source
  are given in [tests/reference/NOTICE.md](tests/reference/NOTICE.md).
