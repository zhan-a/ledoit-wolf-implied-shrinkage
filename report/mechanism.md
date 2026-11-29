# The long-only constraint's implied shrinkage, asset by asset

The decomposition is pre-registered in TARGETS.md section 10 (algebra: report/algebra.md section 3).
The split of the estimators' own shrinkage was specified after the results (TARGETS.md section
10.1). Numbers are read from `data/derived/mechanism_summary.csv` and
`mechanism_by_asset.csv` (`experiments/run_mechanism.py`), `mechanism_own_summary.csv`
(`experiments/run_mechanism_own.py`) and TARGETS.md section 9's `extension_summary.csv`, with the
column named where quoted, for the centred variant over the 565 months from 1979-07 to 2026-07
unless stated.

INFRASTRUCTURE: the multipliers come from the backtest, which runs on free portfolio-level data and
excludes transaction costs. Every quantity below describes covariance matrices at a rebalance.

## The question

TARGETS.md section 9 measures how far the covariance implied by the long-only constraint,
Σ̃ = Σ̂ − (λ1ᵗ + 1λᵗ) of Jagannathan and Ma (2003), sits along the line from the sample covariance S
toward a target T. This note asks which industries carry that coefficient, how much of it survives
the one freedom Jagannathan and Ma's matrix leaves open, and why the identity line describes the
move while the constant-correlation line does not.

## Contributions and the uniform part

The coefficient is the sum over industries of cᵢ = 2λᵢgᵢ/(p‖D‖²), with gᵢ the i-th row sum of
S − T and D = T − S (report/algebra.md section 3). An industry contributes only when its
constraint binds, with the sign of its row sum.

The move −(λ1ᵗ + 1λᵗ) splits orthogonally into a uniform part −2λ̄·11ᵗ, which lowers every variance
and covariance by the same amount, and a remainder. A uniform shift changes every fully invested
portfolio's variance by the same constant, so it changes no minimum-variance portfolio. Conversely,
a matrix Σ̂ − (μ1ᵗ + 1μᵗ) reproduces the long-only weights w only if μ = λ + k1 for some k, since
(Σ̂ − μ1ᵗ − 1μᵗ)w = Σ̂w − μ − (μᵗw)1 must be a multiple of 1 and Σ̂w = ν1 + λ. Within that form the
long-only portfolio fixes everything except the uniform part. Its coefficient is `rho_level`; the
remainder's, `rho_shape`, is the same for every member of the family and is the whole coefficient of
the member nearest Σ̂. The two sum to the coefficient exactly.

## Against the identity: mostly a uniform shift, pushed the same way by every industry

| Row | coefficient, mean | uniform part, mean | remainder, mean | uniform share | remainder, median [IQR] |
|---|---|---|---|---|---|
| sample covariance | 0.201 | 0.168 | 0.032 | 0.838 | 0.030 [0.020, 0.040] |
| Ledoit-Wolf identity | 0.174 | 0.144 | 0.031 | 0.823 | 0.029 [0.020, 0.038] |
| OAS | 0.185 | 0.154 | 0.032 | 0.830 | 0.029 [0.020, 0.039] |

*Table 1.* The constraint's coefficient against the identity, split into the uniform part of its
move and the remainder, centred, 565 months (`mechanism_summary.csv`: `rho_constraint_sum_mean`,
`rho_level_mean`, `rho_shape_mean`, `level_share`, `rho_shape_median`, `rho_shape_q1`,
`rho_shape_q3`). The uniform share is a ratio of means over the months. INFRASTRUCTURE: built on the
backtest's multipliers, free data, no transaction costs.

The constraint's median coefficient against the identity is 0.189 on the sample-covariance row and
0.169 and 0.178 on the Ledoit-Wolf and OAS rows (`extension_summary.csv`); the uniform part, a
shift that leaves every fully invested minimum-variance portfolio unchanged, carries 84%, 82% and
83% of its mean, and the remainder has a median of 0.030, 0.029 and 0.029. The uniform part projects
heavily onto this line because mI − S itself has a large uniform component: 49 industries that move
together share a high common level of covariance, which mI removes. The remainder is the part that,
added to Σ̂, already reproduces the long-only portfolio. In panel (a) of `figures/mechanism.png`,
on the sample-covariance row, the uniform part is the larger in every one of the 565 months and the
remainder is positive in every month.

The prediction made before the run (M9) holds: no industry has a negative row sum against the
identity in any of the 565 months, binding or not (`months_negative_row_sum`), so every binding
industry pushes toward the identity, and the concordance of the contributions is 1 at the median and
both quartiles on the three rows of Table 1. The direction is almost wholly within reach: 94% of
mI − S lies in the subspace that holds every move of Jagannathan and Ma's form (`share_v` median
0.940, interquartile range 0.923 to 0.960), and the move's cosine with that part has a median of
0.961 (`aim`). Hence section 9 found only 12% of the move off this line (`residual_total` median
0.123).

## The same split on the estimators' own shrinkage

Specified after the first tables had been computed (TARGETS.md section 10.1). An estimator's own
move has a uniform part as well, so the same split is applied to it before the two are compared.

An estimator whose target is the identity sets Σ̂ = S + ρ(mI − S), and its move along mI − S has a
component along 11ᵗ, a uniform shift like the constraint's. Let u be the share of
the direction's squared norm along 11ᵗ: over the 565 months its median is 0.785, its quartiles 0.744
and 0.866, and its range 0.601 to 0.895 (`uniform_share_target`). The intensity ρ splits into a
uniform part ρu and a remainder ρ(1 − u), the counterparts of `rho_level` and `rho_shape`. The
uniform part carries 79% of the mean intensity for Ledoit and Wolf's estimator and 78% for OAS
(`own_level_share`), beside 82% and 83% of the constraint's coefficient on the same rows.

| Row | constraint, whole | estimator, whole | ratio | constraint, remainder | estimator, remainder | ratio |
|---|---|---|---|---|---|---|
| Ledoit-Wolf identity | 0.169 | 0.068 | 2.5 | 0.029 | 0.0122 | 2.3 |
| OAS | 0.178 | 0.031 | 5.8 | 0.029 | 0.0075 | 3.8 |

*Table 2.* The constraint's coefficient against the identity and the estimator's own intensity,
whole and with the uniform part of each removed: medians over the 565 months, centred, and the ratio
of the two medians (`extension_summary.csv`: `rho_constraint_median`, `rho_input_median`;
`mechanism_summary.csv`: `rho_shape_median`; `mechanism_own_summary.csv`: `rho_input_shape_median`,
`ratio_of_medians_whole`, `ratio_of_medians_shape`). INFRASTRUCTURE: built on the backtest's
multipliers, free data, no transaction costs.

The split removes about four fifths from both sides, the uniform shift that leaves every fully
invested minimum-variance portfolio unchanged. On remainders the constraint's coefficient is
2.3 times the Ledoit-Wolf estimator's own and 3.8 times the OAS estimator's, against 2.5 and 5.8 on
whole coefficients. The median monthly ratio is 2.5 and 5.0 on remainders and 2.8 and 5.7 on whole
coefficients (`ratio_shape_median`, `ratio_whole_median`). The constraint's remainder exceeds the
estimator's own in 482 of the 565 months on the Ledoit-Wolf row and in 556 on the OAS row
(`months_ratio_shape_above_one`). The ratio on remainders is the smaller of the two in 422 and 474
months (`months_ratio_shape_below_whole`), those in which the constraint's move is more uniform than
the line.

On like quantities the constraint's coefficient remains the larger on both rows. By ratio of medians
the comparison weakens slightly on the Ledoit-Wolf row and by about a third on the OAS row.

## Against the constant correlation: within reach, but missed

On the sample-covariance row 99% of the constraint's move is off the constant-correlation line
(`extension_summary.csv`, `residual_total` median 0.989), and on the constant-correlation
estimator's own row 85% of Σ̃ − S is (0.848). The direction is mostly within reach: three quarters
of F − S lies in the same subspace (`share_v` median 0.757, interquartile range 0.704 to 0.807), so
the form of the adjustment does not rule this line out. The multipliers, however, point almost
perpendicular to it: the cosine of the move with the reachable part has a median of 0.128 (`aim`,
interquartile range 0.078 to 0.168). By the rule fixed before the run (M11) the aim is the main
reason this line misses the move: the median aim is far below the median share even before it is
squared.

The uniform part pulls slightly against this target. Its coefficient has a median of −0.032 on the
sample-covariance row (interquartile range −0.040 to −0.024), against 0.107 for the remainder (0.077
to 0.131), for a mean coefficient of 0.073. The industries pull both ways: in every one of the 565
months at least one binding industry has a negative row sum against F
(`months_negative_active_row_sum`), and in the median month the net contribution is 44% of the gross
(`concordance` median 0.437, interquartile range 0.213 to 0.540). The explanation offered before the
run, that the contributions cancel on this line, is therefore kept under M11's rule. On the
constant-correlation estimator's own row the mean coefficient is 0.008, split into −0.033 for the
uniform part and 0.040 for the remainder, with a median concordance of 0.208.

## Which industries carry it

Against the identity the coefficient is spread thinly: a typical month's contributions are as
concentrated as 25 equal ones (`n_effective` median 25.0 on the sample-covariance row), and each of
the 49 industries binds in at least one month. The ten largest mean contributions over all 565
months, on the centred sample-covariance row:

| Industry | Months binding | Mean contribution |
|---|---|---|
| Cnstr, construction | 565 | 0.0089 |
| Steel, steel works | 560 | 0.0084 |
| RlEst, real estate | 376 | 0.0076 |
| Softw, computer software | 484 | 0.0076 |
| Fun, entertainment | 549 | 0.0073 |
| Txtls, textiles | 546 | 0.0072 |
| Coal | 527 | 0.0071 |
| BldMt, construction materials | 565 | 0.0070 |
| Hlth, healthcare | 557 | 0.0064 |
| Fin, trading | 565 | 0.0064 |

*Table 3.* Mean contribution to the coefficient against the identity, centred sample-covariance row
(`mechanism_by_asset.csv`: `months_active`, `mean_contribution`). The 49 means sum to the mean
coefficient of 0.201, of which 84% is the uniform part, a shift that leaves every fully invested
minimum-variance portfolio unchanged; the remainder's median on this row is 0.030
(`mechanism_summary.csv`). INFRASTRUCTURE: built on the backtest's multipliers, free data, no
transaction costs.

These industries bind in most months, with median row sums against the identity between 0.105 and
0.146 (`median_row_sum`). Real estate binds in only 376 months but has the largest median multiplier
of the ten, 0.00063 (`median_lambda_active`). Utilities bind in 26 months, precious metals in 126
and food products in 257, with the three smallest mean contributions. Panel (b) shows all 49. The
uncentred variant has the same ten industries in a different order.

## The uncentred variant

One comparison line per headline number (C1). Against the identity the uniform share is 0.841 on
the sample-covariance row and the remainder's median 0.030; against the constant correlation the
median `share_v` is 0.758, the median `aim` 0.125 and the median `concordance` 0.443. For the split
of the estimators' own shrinkage, the median of u is 0.794, the estimators' own remainders have
medians of 0.0109 and 0.0072, and the ratios of medians are 2.6 and 5.8 on whole coefficients and
2.6 and 4.1 on remainders (2.6 and 5.4 at the median month; `mechanism_own_summary.csv`).

## What the results establish

- The decomposition is exact: the contributions sum to section 9's stored coefficient on all
  9,040 rows of its grid, and the uniform part and the remainder sum to them.
- Section 9's coefficient is what Σ̃ measures. It is read with its remainder beside it (TARGETS.md
  section 10, rule M10) and compared with the estimators on like quantities, whole with whole or
  remainder with remainder (section 10.1).
- On remainders the constraint's coefficient is 2.3 and 3.8 times the estimators' own by ratio of
  medians (Table 2).
- The remainder is the part common to every matrix of Jagannathan and Ma's form that reproduces the
  long-only portfolio. A positive multiple of the matrix leaves the weights unchanged as well, and
  both remainders keep that freedom.
- Every number describes covariance matrices at each rebalance.

## How the numbers were checked

- The gates fixed before the run (TARGETS.md section 10) hold: the contributions against the
  stored coefficient, the rebuilt windows and ‖D‖² against the stored ones, the projection
  onto the subspace and the stored cos θ, the per-industry means against the mean coefficient, a
  recomputation from the stored files alone and a byte-for-byte rerun. `run_mechanism.py` prints
  each gate's largest miss.
- The tests also recompute every column from the stored inputs joined by industry name,
  independently of the script's functions, with or without French's data.
- For the split of the estimators' own shrinkage (TARGETS.md section 10.1): the two estimators'
  moves lie on the identity line to rounding (`residual_input` at most 3.9e-30 in
  `extension_per_date.csv`), so the split is exact; u stays below the share of the direction that
  the constraint can reach; and a second route to u, through the stored uniform coefficient and
  the multipliers, agrees to rounding.

## Reproducing

```
# after run_extension.py; needs the archives (data/vintage/README.md)
python experiments/run_mechanism.py
# after run_mechanism.py; reads stored tables only
python experiments/run_mechanism_own.py
# writes figures/mechanism.png
python figures/plot_mechanism.py
# the checks on the stored files need no archives
pytest -q tests/test_mechanism.py tests/test_mechanism_own.py
```

`figures/mechanism.png`: (a) the uniform part and the remainder of the coefficient against the
identity, month by month, on the centred sample-covariance row; (b) every industry's mean
contribution on the same row. INFRASTRUCTURE: built on the backtest's multipliers, free data, no
transaction costs.

## Reference

Jagannathan, R. and Ma, T. (2003). Risk reduction in large portfolios: why imposing the wrong
constraints helps. *Journal of Finance* 58(4), 1651-1683.
