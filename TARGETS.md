# Reproduction targets and acceptance criteria

**Source of truth:** Ledoit & Wolf (2004), "A well-conditioned estimator for large-dimensional
covariance matrices," *Journal of Multivariate Analysis* 88(2), 365-411 (the "JMVA paper"). The
PDF is available from the ENS-Lyon
mirror, `https://perso.ens-lyon.fr/patrick.flandrin/LedoitWolf_JMA2004.pdf`. Page references are
journal pages.

**Pass criterion:** reproduced curves and values within Monte-Carlo error of the paper's printed
values, which carry simulation noise (1000 replications, standard errors printed in Table 2).

The designs, printed values and tolerances of T1 to T4 were fixed before any simulation was run;
the resolution of ambiguity A1 and the form of T2's comparison were settled after simulated results
existed.

---

## 1. Required targets

### T1. Table 2 (p. 385): risk and PRIAL at the central design

1000 Monte-Carlo replications at the central values p/n = 1/2, α² = 1/2, p·n = 800, i.e.
**p = 20, n = 40** (§4.3, p. 385).

| Estimator | S (sample) | S* (shrinkage) | Ŝ_EB | Ŝ_SH | Ŝ_MX |
|---|---|---|---|---|---|
| Risk (avg loss, 1000 sims) | 0.5372 | 0.2723 | 0.5120 | 0.3076 | 0.3222 |
| Std error on risk | (0.0033) | (0.0013) | (0.0031) | (0.0014) | (0.0014) |
| PRIAL | 0.0% | 49.3% | 4.7% | 42.7% | 40.0% |

**Core columns (required): S and S*.** The asymptotic PRIAL at the central design is exactly 50%
(T4); the paper's simulated 49.3% is the calibration anchor. Ŝ_EB, Ŝ_SH, Ŝ_MX: section 3.

### T2. Figure 8 (p. 387): PRIAL vs the product p·n

- **Design:** p/n = 1/2, α² = 1/2, p·n over the 9 (p, n) points the x-tick labels name:
  **(3,6), (5,10), (10,20), (15,30), (20,40), (25,50), (30,60), (35,70), (40,80)**.
  1000 replications per grid point in the paper; `figure8_grid.csv` is run at 20,000. Vertical
  reference line at 20×40.
  **Caveat, from the printed curves:** they have vertices between the labelled ticks (e.g. a local
  peak near ~4×8, wiggles between later tick pairs), so the paper's simulation grid, never stated,
  was denser than the labels (plausibly every integer p with n = 2p). The recreation uses the 9
  labelled points, looks smoother, and is compared at those x-positions only.
- **Axes:** x = p·n (grid above), y = PRIAL in %, range 0-100 (ticks every 10).
- **Expected shape (from the printed figure + §4.3.3 text):** S* (solid) rises from ≈30% at 3×6
  and converges to its asymptotic value **50%**; Ŝ_EB (dotted) decays from ≈23% at 3×6 through
  ≈5% at 20×40 (Table 2: 4.7%) down to ≈2-3% at 40×80; Ŝ_SH / Ŝ_MX hover ≈40-45%. S* has
  lower risk than Ŝ_SH/Ŝ_MX except when n < 20.
- **Deliverable:** the simulated PRIAL and its Monte-Carlo standard error at the nine labelled
  points (`data/derived/figure8_grid.csv`), drawn with the analytic 50% asymptote and without a
  digitised overlay, since the printed vertices' design points cannot be identified. The printed
  left-end reading of roughly 30% against the simulated 27.09 (0.36) at 3×6 is stated as
  unresolved.

### T3. Figure 9 (p. 388): condition number vs the ratio p/n

- **Design:** p·n = 800, α² = 1/2, p/n over the exact (p, n) grid the x-tick labels name:
  **(4,200), (5,160), (8,100), (10,80), (16,50), (20,40), (25,32), (32,25),
  (40,20), (50,16), (80,10), (100,8), (160,5), (200,4)**. Vertical reference line at 20/40.
- **Metric (§4.4, p. 387):** the **average condition number over 1000 replications for S and
  S*** (the paper's averaging clause covers only those two); the true Σ's condition number is
  plotted "for comparison", its aggregation unstated (part of A1; under a fresh draw per
  replication presumably also an average). Three curves; Ŝ_EB/Ŝ_SH/Ŝ_MX are not computed in §4.4.
- **Axes:** x = p/n (grid above), y = condition number, range 0-60.
- **Expected shape:** S (dotted) blows up as p/n → 1 and exits the frame (S is singular for
  p > n, A2); Σ (dashed) rises gently ≈10 → ≈42; S* (solid) starts ≈9 (already below Σ),
  declines to a minimum of ≈3 around p/n ≈ 2-3, then rises to ≈22 at p/n = 50, bounded
  throughout. S is always worse-conditioned than Σ; S* is always better-conditioned than Σ.
- **Outcome:** a partial reproduction. Every S* assertion holds; three of the nine pinned
  assertions (Σ rising, S rising, S above Σ) fail at small p, for the reason given under A1.

### T4. Closed-form + analytic anchors (not figures, but pass/fail checks)

- **sklearn oracle:** `lw_identity(X)` (shrinkage intensity and estimate) must agree with
  `sklearn.covariance.LedoitWolf` to ~1e-6 on identical inputs, centering conventions pinned by A3.
- **Analytic asymptotic PRIAL** (§4.2, p. 384): PRIAL∞ = (p/n)/(p/n + α²) × 100, the paper's
  "speed of light" and the arbiter between a bug and noise; 50% at the central design. Simulated
  PRIAL must converge to this curve as p·n grows (Figure 8); at the central design
  `test_simulated_prial_converges_to_analytic_curve` allows three Monte-Carlo standard errors.

## 2. Definitions the targets depend on

- Norm: ‖A‖² = tr(AAᵗ)/p, so the identity has norm 1 (§2, p. 367; §2.1, p. 368; Definition 1,
  p. 376). Loss = ‖Σ̂ − Σ‖²; risk = E[loss] ≈ average over 1000 replications.
- PRIAL(Σ̂) = (E‖S−Σ‖² − E‖Σ̂−Σ‖²) / E‖S−Σ‖² × 100 (§4, p. 382-383).
- Data-generating process (§4.2, p. 384): X normal, mean 0; Σ diagonal without loss of
  generality; eigenvalues drawn from a log-normal distribution with grand mean μ = 1 and
  dispersion α²; sample covariance S = XXᵗ/n (§2, p. 367; §3.2, p. 377: divisor n, no centering,
  the mean is known 0).

## 3. Scope decision on the comparison estimators (Ŝ_EB, Ŝ_SH, Ŝ_MX)

The required targets are Figure 8's PRIAL of **S* over S**, Figure 9's condition number of **S*
against S**, and Table 2's 1000-replication risk comparison. Table 2 and Figure 8 also carry three
comparison estimators:

- **REQUIRED:** S, S* (all targets); Σ's condition number in Fig 9 (free, it is the true matrix).
- **OPTIONAL, dropped if not completed:** Ŝ_EB (eq 18) and Ŝ_MX (eq 20), closed forms, ~10 lines
  each; they complete Table 2 and Figure 8.
- **EXCLUDED by default:** Ŝ_SH (eq 19), which needs an ad-hoc isotonic-regression step and a
  "better of Stein/Haff per simulation" selection rule (§4.1.2 main text; caveats in footnotes
  2-3), a cost and ambiguity out of proportion for a non-required column. The dropped column is
  disclosed wherever Table 2 or Figure 8 is reported.

## 4. Ambiguities in the paper and their handling

- **A1: eigenvalue-draw convention.** "Eigenvalues are drawn according to a log-normal
  distribution. Their grand mean μ is set equal to one" (§4.2). Unstated: (i) fresh iid draw per
  replication vs one fixed spectrum per grid point; (ii) μ = 1 enforced in distribution
  (E[λ] = 1) vs by renormalizing each draw; (iii) α² as the lognormal's variance vs the realized
  cross-sectional dispersion ‖Σ − μI‖². The analytic curve and Table 2 arbitrate between readings.

  **Branches (ii) and (iii): realized moments.** The paper defines α² = ‖Σ − μI‖² (§2.1, p. 368),
  a deterministic functional of the realized Σ alongside μ = ⟨Σ, I⟩; §4.2 (p. 384) calls it "the
  cross-sectional dispersion of population eigenvalues" and sets the central value, "1/2 for α²".
  Both moments are therefore held exact per replication: realized μ = 1 and realized
  ‖Σ − μI‖² = α². `draw_covariance(convention="realized")` solves for the log-normal parameters in
  log space, which keeps every eigenvalue positive; an affine shift-and-scale hits the same moments
  but drives ~17% of draws negative at the central design.

  The other reading, `convention="population"`, takes α² as the log-normal's population variance
  (σ²_log = ln(1+α²), μ_log = −σ²_log/2, so that E[λ] = 1 and Var[λ] = α²), drawn fresh per
  replication, with the realized dispersion free. At p=20, α²=1/2 that dispersion averages 0.476
  with sd 0.50, and the realized grand mean μ has sd 0.16, so the simulation runs away from the
  design point it reports. The convention stays available and under test, so that item 1 of
  section 11 remains reproducible.

  Effect on the numbers (p=20, n=40, α²=1/2, 1000 replications):

  | | risk S | risk S* | PRIAL |
  |---|---|---|---|
  | Paper, Table 2 | 0.5372 (0.0033) | 0.2723 (0.0013) | 49.3% |
  | `convention="population"` | 0.5578 (0.0069) | 0.2511 (0.0044) | 54.99% |
  | `convention="realized"` | 0.5424 (0.0035) | 0.2700 (0.0012) | 50.22% (0.33) |

  **Branch (i) is open.** The implementation draws Σ fresh per replication. No evidence
  distinguishes this from one Σ held fixed per design point, and Table 2 cannot: risk of S depends
  on Σ only through μ and α², and five fixed Σ with condition numbers from 9.1 to 18.0 give PRIAL
  between 48.49% and 49.68%, against 49.58% for redrawn Σ and the paper's 49.3%
  (`data/derived/fixed_sigma_check.csv`). Condition numbers depend on the extreme eigenvalues,
  which μ and α² do not pin, so T3 is the only target sensitive to branch (i). At small p the
  realized construction fails three of T3's nine assertions: forcing the realized dispersion to
  exactly α² with four or five eigenvalues sometimes requires eigenvalues near zero, and those draws
  dominate the mean condition number, 2.8×10⁸ for Σ at p = 4 against a median of 7.4. §4.4 averages
  S and S* over 1000 replications but reports "the condition number of the true covariance matrix"
  for Σ, an unstated hint at one fixed Σ per design point. Branch (i) and the small-p construction
  remain open; any replacement is pinned here from the text before it is run against Figure 9.
- **A2: condition number of S where p > n.** S is singular there (κ = ∞); the printed Fig 9 lets
  the S curve leave the frame. S is plotted only where p < n, and the cut is disclosed.
- **A3: sklearn conventions.** Pin `assume_centered=True` (paper: known zero mean, divisor n) when
  cross-checking; document the (n, p) data orientation flip (paper's X is p×n, code takes n×p).
- **A4: notation slippage in eq (21).** The paper prints "b²" for the fast computational form
  of what Lemma 3.4 calls b̄² (the pre-clipping quantity). The code reads it as b̄², `b2_bar` in
  `estimators.lw_scalars`.

## 5. Explicit non-targets

- Figures 6, 7, 10, 11 (PRIAL vs p/n; PRIAL vs α²; condition number vs α²/μ²; condition number
  vs p·n): not gates and not claimed.
- The Honey (2003/2004 JPM) CRSP tables, on paywalled data; the backtest is a labeled free-data
  analogue.
- Digit-exact matching of any Table-2 entry (MC noise).
- Nonlinear shrinkage, forecasting or alpha, novelty claims, tradable-backtest claims.

## 6. Build acceptance criteria

The criteria of this section were fixed after the measurements of section 7 and before any loader
or optimizer code was written, except T5.1's provision for data files that are not distributed;
every criterion is checked by a test written before the module it tests.

### T5. Kenneth French data loader (`src/covest/data/french.py`)

Scope: monthly value-weighted returns of the 49 Industry Portfolios and of the 100 Portfolios
Formed on Size and Book-to-Market, and the monthly risk-free rate from the Fama/French 3 Factors
file. Both universes are re-formed at the end of each June from the NYSE, AMEX and NASDAQ stocks
existing then, with prior-year accounting data (French's construction notes), so the choice of
universe carries no survivorship selection. The 100 are a 10 x 10 grid of portfolios.

- **T5.1 Frozen vintage.** Each file is downloaded once, its download date in the filename; its
  SHA-256, recorded in `data/vintage/README.md`, fixes the vintage. French publishes no terms
  permitting redistribution, so the files are not distributed. The loader looks in the directory
  named by `COVEST_FRENCH_DIR`, then in `data/vintage/`, and downloads from French's library only
  when neither holds a copy; whatever it finds is hashed against the recorded vintage before it is
  read. A different hash stops the run unless `COVEST_ACCEPT_NEW_VINTAGE=1`, which warns and
  passes the observed hashes to the run's sidecar. The refusal in `french.verify_archives` is
  negative-tested. A test recomputes every hash; tests that need the files skip, with the reason,
  when no copy is present.
- **T5.2 Block by header, not by line number.** Each portfolio file's monthly value-weighted block
  is located by its full title line, matched exactly (section 7); the factors file's monthly block,
  which has no title line, by its 6-digit YYYYMM dates. A test asserts, on the vintage file, the
  block's first month, last month, column count (49 or 100) and at least one cell value: the annual
  block fails it, and the equal-weighted block, which shares the first three, fails on the cell
  value.
- **T5.3 Missing codes.** -99.99 and -999 become NaN, compared as floats, since the code is
  spelled two ways (section 7). A test asserts neither value survives anywhere in the loaded data;
  the NaN count per universe is reported. -999 never occurs in this vintage and is stripped
  defensively, with no test requiring its presence; -100.0 is genuine data, so the sentinel test is
  not widened.
- **T5.4 Units.** Percent becomes decimal. A test checks one row of the vintage file against its
  raw text divided by 100, exactly.
- **T5.5 Start date checked, not assumed.** A test finds the first month in which all 49
  industries are populated and asserts the measured value, 1969-07 (section 7). Every span is
  computed from the data (C4).
- **T5.6 Coverage of the 100-portfolio universe reported before use.** The loader reports that
  universe's first fully populated month and its missing cells after it. The grid never completes
  (section 7), and the universe is de-scoped (9.0, D1).
- **T5.7 Alignment.** Returns and the risk-free rate share one monthly index over their common
  span, asserted by a test. Excess returns are computed by the backtest, not the loader.
- **T5.8 Delisting returns disclosed.** French's documentation does not say whether a firm's
  final return at delisting is included; missing delisting returns in CRSP are known to be large
  and negative on average (Shumway 1997, *Journal of Finance*), concentrated among small firms. The
  free files cannot correct this, and it is stated as a limitation. T5.6's coverage report flags
  the portfolios with measured missing cells, wherever in the grid they fall (section 7).

### T6. Optimizer (`src/covest/optimize.py`)

- **T6.1 Closed-form GMV.** `gmv_closed_form(Σ)` returns w = Σ⁻¹1 / (1ᵗΣ⁻¹1), computed with a
  linear solve. Tests: weights sum to 1 within 1e-12; for diagonal Σ, wᵢ is proportional to
  1/σᵢ²; one hand-computed 2×2 case.
- **T6.2 The closed-form gate.** The QP with only the budget constraint reproduces the closed form
  within 1e-6 on every weight, on at least three random positive-definite Σ, one of them with a
  condition number above 1e3.
- **T6.3 KKT conditions, not solver status.** For min wᵗΣw subject to 1ᵗw = 1, w ≥ 0 and, when
  a cap is given, w ≤ w̄: the returned w, λ and δ satisfy primal feasibility, λ ≥ 0, δ ≥ 0,
  complementary slackness λᵢwᵢ = 0 and δᵢ(w̄ − wᵢ) = 0, and stationarity, each within 1e-6. A
  mis-signed or mis-ordered multiplier fails here. `optimize.kkt_residuals`, from which every T6.3
  assertion reads, is itself negative-tested.
- **T6.4 A second solver agrees.** Long-only weights match an independent solver within 1e-5:
  non-negative least squares with an active-set identification and an exact KKT solve (section 7
  rules out SLSQP). A failure of T6.4 is adjudicated with an exact certificate before either
  implementation is touched (T6.6).
- **T6.5 Multiplier scaling pinned by the Jagannathan-Ma self-oracle.** The λ returned must be
  the λ in S̃ = S − (λ1ᵗ + 1λᵗ) of Jagannathan & Ma (2003), Proposition 1, p. 1655. For the
  unconstrained GMV of S̃ to equal the long-only weights, S̃w = Sw − λ − 1(λᵗw) = Sw − λ must be
  proportional to 1, so stationarity reads Sw = ν1 + λ, the multiplier of min ½wᵗSw. A solver
  minimizing wᵗSw returns 2λ, which passes every other test. The self-oracle test is T8.1.
- **T6.6 No silent regularization.** No ridge term is added; every matrix the backtest passes is
  invertible (S with n = 120 above p, and S*). A singular Σ raises in the closed form, and any
  solver status other than optimal raises in the QP. No linear-algebra call raises reliably on a
  numerically singular matrix (section 7), so the raise is an explicit eigenvalue or
  condition-number guard, not an inherited `LinAlgError`. A failed solve raises `RuntimeError` in
  `optimize.gmv_long_only`, which nothing in `backtest.run_backtest` catches, so the run aborts and
  the failed run is the record: the solve is diagnosed, not patched. `backtest_skipped.csv`
  therefore never records a failed solve (9.7). A patch that proves unavoidable is stated in the
  code and wherever the affected results are reported. No solve failed in the recorded run.
- **T6.7 Solver settings written down.** Tolerances tight enough to meet T6.3 are fixed in two
  module-level constants, `optimize.CLARABEL_OPTS` and `optimize.OSQP_OPTS` (values and measured
  reasons in section 7). The acceptance tolerance is `KKT_TOL` (C2).
- **The weight cap.** `gmv_long_only(Sigma, w_upper=None)` supports a cap, returns δ, and is
  tested with a cap, so that `implied.require_uncapped` guards a reachable condition. No backtest
  run uses a cap, since the two-term S̃ is wrong under one (Jagannathan, Ma and Zhang 2019,
  eq. (10); T8.4).

---

## 7. Measured facts

Measured on the vintage files and the installed solvers before any loader or optimizer code was
written, except the estimator measurements and the real-panel intensities at the end of the
section, which were taken during the build and before the backtest was written.

### Start date of the 49-industry panel (T5.5)

The first month with all 49 industries populated is **196907**. The binding column is `Hlth `
(Healthcare), missing continuously from 192607 through 196906; `Soda `, `FabPr`, `Guns ` and
`Gold ` begin at 196307 and `Softw` at 196507. From 196907 to 202607 the block has zero missing
cells across all 685 months.

With a 120-month window the first evaluation month is 197907, after the 1973-75 recession. An
earlier start, with a per-rebalance column drop for Healthcare, would give a universe of varying
size; that run is declined (section 8, scope decision 3), and the 1973-75 exclusion is a stated
limitation (C4).

### Block location (T5.2)

The full line `  Average Value Weighted Returns -- Monthly`, with exactly two leading spaces, is
unique in each portfolio file. The substring `Average Value Weighted Returns` also matches the
annual block, and `-- Monthly` the equal-weighted block. The factors file has **no title line for
its monthly block**, and its two column headers are byte-identical. The value-weighted and
equal-weighted monthly blocks share first month, last month and column count.

### Missing-value codes (T5.3)

`-99.99` in the 49-industry file, `-99.9900` in the 100-portfolio file, whose value-weighted
monthly block never contains the exact string `-99.99`, so a `na_values=['-99.99']` filter
silently misses all 1,453 missing cells there. `-999` never occurs in this vintage. `-100.0`
occurs twice as genuine data.

### Coverage of the 100-portfolio universe (T5.6, T5.8)

Its first fully populated month is 194507, but missing cells recur intermittently through the
file's final month: there is no month after which the grid is complete. They concentrate in the
**big, high-book-to-market** corner.

### Multiplier scaling (T6.5)

`cp.quad_form(w, S)` without the one-half returns exactly twice the multipliers of
`0.5 * cp.quad_form(w, S)`, with bit-identical weights (max weight difference 5.55e-17, multiplier
ratio 2.0 to 3.3e-17).

### The independent solver (T6.4)

Measured against exact rational optima, `scipy.optimize.minimize(method='SLSQP')` reports success
while exceeding T6.4's 1e-5 tolerance on 15 of 71 certified problems, with a worst error of 2.4e-1
at high condition number. T6.4's non-negative least squares agrees with CVXPY to **3.5e-10** in
0.135 ms; at condition numbers around 1e8 the convex solvers are the less accurate side.

### Singular matrices (T6.6)

No linear-algebra call reliably raises on a numerically singular Sigma: across a collinearity
sweep, `np.linalg.solve`, `np.linalg.inv` and `np.linalg.cholesky` each returned or raised
depending on rounding noise in the smallest eigenvalue, and `np.linalg.pinv` returned a finite
answer in every case, the silent regularization T6.6 forbids.

### Solver settings (T6.7)

Default **CLARABEL** with `tol_gap_abs = tol_gap_rel = tol_feas = 1e-13, max_iter = 400`; worst
absolute KKT residual 1.0e-13 across a 120-problem sweep. Cross-check **OSQP** with
`eps_abs = eps_rel = 1e-10, max_iter = 100000, polishing=True`. Measured reasons, each a silent
failure at looser settings:

- CVXPY's default solver choice is OSQP at `eps = 1e-5`, whose worst KKT residual over the sweep
  was 1.3e-5, above T6.3's 1e-6 on several problems.
- OSQP with `polishing=False` degrades the multipliers from 1.1e-16 to 7.2e-6.
- At CVXPY defaults, OSQP reported `optimal` on a capped problem with **all-zero cap multipliers
  while three caps bound**, so `implied.require_uncapped` would pass on a capped problem and
  produce the two-term S-tilde, which is wrong under a cap (T8.4).
- CLARABEL at default tolerance leaves multipliers up to 9.3e-7 on constraints slack by 1e-3, at
  the edge of `implied.ACTIVE_TOL` (1e-6), where active-set detection becomes unreliable.

### How the multipliers are read

`lambda` and `delta` are the `dual_value` of the constraint objects for `w >= 0` and
`w <= w_upper`. CVXPY returns both non-negative regardless of how the inequality is spelled. The
budget equality's dual needs a sign flip. **`cp.Variable(p, nonneg=True)` yields no dual at all**:
the bound is enforced in canonicalisation, no constraint object exists, and the solve still
reports `optimal` with plausible weights. Duals are also populated after an `infeasible` solve;
only `status == OPTIMAL` certifies them.

### Environment hazard

`scipy.linalg.cholesky(S, lower=True)` (scipy 1.18.0, numpy 2.5.1, darwin arm64) leaves non-zero
values in the strict upper triangle for p >= 33, so `||L L' - S||` is around 1e-2, against 1e-16
for a correct factor. It is clean for p <= 32, and at every size with `lower=False` or with
`np.linalg.cholesky`. Both project universes (49 and 100) are above the threshold, so
`np.linalg.cholesky` is required.

### Estimator measurements (T9)

**T9.1.** `lw_const_corr` agrees with the Wolf-lab `covShrinkage` reference to at most
**6.66e-16**, worst at n = p = 30, across the six shapes of the parametrized test including p > n,
and with an exact-fraction computation of the printed display form to the last bit. The vendored
file's trailing demo block, which reads a hard-coded Windows path at import time, is removed and
nothing inside the function is touched; `tests/reference/NOTICE.md` records the SHA-256 of the
file as retrieved and its two licence notices, both kept verbatim.

**T9.3.** `sklearn.covariance.oas` states in its own Notes that it departs from equation (23),
dropping both occurrences of 2/p "because for a large p, the value of 2/p is so small that it
doesn't affect the value of the estimator" (sklearn 1.9.0), so it computes equation (23)'s p → ∞
limit and cannot be an oracle for the published formula. Measured gap, at n = 40p so neither
variant clips: 1.3e-2 at p = 3, 1.0e-3 at p = 10, 1.2e-5 at p = 100. Published ρ̂ is strictly the
smaller of the two, since the 2/p terms cut the numerator and raise the denominator. The test
reinstates sklearn's omission and requires exact agreement, which isolates the 2/p terms as the
only difference, and adds a p = 3 fixture where the two are 21/37 and 9/13, 0.125 apart. Where the
denominator vanishes sklearn returns ρ̂ = 1, except at p = 1, where it short-circuits to 0.0 and
eq (23) is 0/0.

**T9.5.** At p = 2 the constant-correlation target equals S for any data, r̄ being the single
sample correlation, so γ̂ is zero in exact arithmetic and the zero-dispersion guard should trigger.
It misses in 454 of 500 draws and triggers in 46: r̄ sums S/√(s_ii s_jj) over ordered pairs
including the diagonal, whose entries are 1 only to roundoff, so γ̂ usually lands at ~1e-33, κ̂/n
overflows the clip, and δ̂* returns 1. The returned matrix is S to ~2e-16 either way, so only the
reported intensity differs, and at p = 2 it is meaningless. No tolerance is added: the reference
behaves identically, C3 admits nothing below P_MIN = 3, and a tolerance would break exact parity.
The guard is reachable and tested: identical columns give γ̂ = 0 exactly in 387 of 500 seeds,
since F's off-diagonal is r̄·√(s_ii s_jj) and its bitwise agreement with s_ij depends on that
product's rounding. Zero-variance columns raise, since no correlation exists there.

### Shrinkage intensity on the real panel

Measured on the 49-industry excess-return panel from 196907, 48 non-overlapping-start windows of
120 months, centred per C1, p = 49:

| estimator | min | median | max | at the clip |
|---|---|---|---|---|
| `lw_const_corr` | 0.1403 | 0.2691 | 0.5009 | 0 of 48 |
| `lw_identity` | 0.0343 | 0.0687 | 0.1234 | 0 of 48 |
| `oas` | 0.0263 | 0.0306 | 0.0649 | 0 of 48 |

The intensity never clips on real data, so T9's REPORTED per-rebalance intensities are interior
throughout and T8 can read them as continuous quantities. The constant-correlation estimator
shrinks roughly four times as hard as the identity one on this panel, with OAS the mildest. This
is a difference in behaviour; performance is T7's question.

On simulated data with near-constant correlation, including any single-factor design with similar
loadings, δ̂* clips to 1 because the target is then nearly correct; tests needing an interior
intensity generate heterogeneous correlations.

---

## 8. Build acceptance criteria: backtest, extension, remaining estimators

Pre-registered: the criteria of this section and the operational specification of section 9 were
fixed before any backtest, extension or remaining-estimator code was written, except for the
corrections made after the build that section 11 lists.

### Conventions, each pinned once

- **C1 The estimation window.** 120 contiguous months of excess returns, centred once, in the
  engine, by one named function, with divisor n. The uncentred convention runs the same admitted
  months and is REPORTED as exactly one comparison table. **Estimators never centre**: each forms S
  with divisor n from the array it is handed, so ambiguity A3, T4's sklearn oracle and every hand
  fixture hold as stated.
- **C2 Two tolerances.** `KKT_TOL` = 1e-6, the T6.3 acceptance residual; every weight, multiplier
  and slackness threshold below is a multiple of it. The solver's own setting from section 7
  (CLARABEL 1e-13, OSQP 1e-10) is in `optimize.CLARABEL_OPTS` and `optimize.OSQP_OPTS` and appears
  only in solver configuration. `implied.ACTIVE_TOL` is `KKT_TOL`. **The estimator oracles keep
  their own tolerances** (T4's sklearn oracle: rtol 1e-8 on the estimate, 1e-10 on the intensity).
- **C3 Admission, applied once, before any estimator.** A column is admissible at month t if its
  120-month window and its month-t return have no missing value and its window variance is
  positive, in the magnitude-relative sense of 9.2. A rebalance runs if at least three columns are
  admissible, and is otherwise skipped for every strategy and both conventions alike. **No
  imputation.** Skipped months are listed.
- **C4 Spans are computed, never written down.** Every start date comes from `french.coverage()`.
  For orientation only: the 49 industries begin 1969-07 and the first evaluation month is 1979-07
  (section 7).
- **C5 Settled, not reopened.** The centring convention and its two variants (C1); the start date
  (C4, section 7); OAS from the published formula (T9.3); the de-scope of the 100-portfolio
  universe (9.0, D1); `implied.ACTIVE_TOL` equal to `KKT_TOL` and the absolute-multiplier
  comparison in `require_uncapped` (C2, T8.4); the extension's headline (T8.3); the measured facts
  of section 7.

### T7. Rolling backtest (`src/covest/backtest.py`)

One engine, one universe (the 49 industries, 9.0 D1), monthly rebalance, hold one month. Labelled
INFRASTRUCTURE, a free-data analogue, in the code, in the run's sidecar and in every caption that
quotes one of its numbers.

GATED:

- **T7.1 No lookahead.** Three checks. A truncated re-run, `run_backtest(data.loc[:t])`, reproduces
  the full run's row for month t at pinned anchors (first, second, every 60th, second-to-last; at
  the last, truncation would compare a run with itself). Perturbing only month t's returns leaves
  w_t unchanged and moves that month's realised return; perturbing only RF_t leaves w_t unchanged;
  an asset missing its month-t return is excluded by admission (9.2), tested separately. On every
  rebalance the engine, through `backtest.check_window`, asserts that the window ends before t, has
  length 120, and equals a generated contiguous index; each of the three assertions is
  negative-tested with a malformed window. *Catches:* a mean over the whole panel, RF off by one
  month, a window reaching into t, and an admission filter that looks at months after t (the
  fixtures include a panel with holes after t).
- **T7.2 One array, hashed.** Exactly one array per (universe, convention, date), built by the one
  function that forms excess returns and centres them, passed to every estimator, hashed before and
  after each call. *Catches:* one estimator receiving differently prepared data.
- **T7.3 The window is what it claims.** At three pinned rebalances the array equals, elementwise,
  an independent reconstruction of `(returns − rf)` minus its column means, and for the
  sample-covariance strategy the matrix handed to the optimizer equals `sample_cov` of that array.
  A negative-tested checker, `tools/check_centring.py`, requires exactly one centring call in the
  engine and none in `covest.estimators`; it resolves names bound to a `.mean(...)` call, so the
  two-statement spelling `mu = X.mean(axis=0)` then `X = X - mu` counts as a centring. *Catches:* a
  second, silent centring.
- **T7.4 One date index.** Every strategy carries the same admitted dates, the realised strategy set
  equals the declared set (9.3) minus a named absent list, and no return is NaN. *Catches:* a solver
  failure silently dropping one date for one estimator.
- **T7.5 Admission** exactly as C3, with the skipped months listed.
- **T7.6 Metric identities.** `sharpe_ann × sd_ann_excess == 12 × mean(monthly excess)` to 1e-12;
  a constant return series gives standard deviation 0; a buy-and-hold portfolio has turnover
  exactly 0; one hand-computed five-number case pins ddof=1 and the √12. *Catches:* annualising a
  mean by √12, mixing excess and net bases, dropping turnover's drift term or its one-half.
- **T7.7 Long-only invariants.** On long-only rows, weights sum to 1 within `KKT_TOL` and no weight
  is below −`KKT_TOL`. *Catches:* a silent short position.
- **T7.8 Determinism.** On the platform that wrote the stored files, which
  `backtest.sidecar.json` records, a re-run reproduces every stored CSV byte for byte against
  the stored bytes. On any other platform, every non-float column and every window hash match
  exactly, the NaN pattern matches, and every float column agrees to `atol = 1e-9` (9.7). The
  three byte comparisons go through one function, whose negative test asserts that it raises on a
  corrupted copy and passes the stored file. The test reports every column's worst deviation
  before failing. *Catches:* an unseeded path, a dict iteration order reaching the output, or a
  stored file that no longer matches its producer.
- **T7.9 The multipliers are persisted.** Per (universe, convention, date, estimator) the engine
  writes the full λ vector, the active set, and `w_upper` (asserted absent). *Catches:* the
  extension re-solving every date, a second implementation of the one solve it reads.

REPORTED, never gated: every metric (both annualised standard deviations, Sharpe, turnover, weight
diagnostics, condition number), the coverage report, the regime subsets, and the single uncentred
sensitivity table, of which the tests check only the row count.

- **T7.10 Nothing gates a favourable result.** No criterion requires shrinkage to lower risk, lower
  turnover, raise Sharpe, or beat 1/N. A negative-tested checker, `tools/check_no_ranking.py`,
  fails any test body that ranks or orders a metrics frame, or compares two metrics with an
  ordering operator (a metric name on both sides), excepting T7.4's strategy-set test and T9.2's
  differs-from assertion. Comparing a metric with a fixed bound is an invariant and stays legal.
- **T7.11 Regimes are defined in advance.** Crisis and calm months are labelled by objective rules
  on the market series, fixed before the first run: high trailing-volatility months (R1) and
  severe or tail single-month market returns (R2a, R2b), with calm as the remainder (R4), as frozen
  in 9.9. NBER recession months (R3) are declined (9.0, D3), and no drawdown rule is used (9.12
  item 2). Subsets with fewer than 24 months are described and carry no comparison. Every regime
  sentence names its subset, its month count and its standard error (9.13). The headline table is
  49 industries, centred, all admitted months.

### T8. Jagannathan-Ma extension (`src/covest/implied.py`)

GATED:

- **T8.1 The self-oracle.** The unconstrained minimum-variance portfolio of
  S̃ = Σ̂ − (λ1ᵀ + 1λᵀ) reproduces the long-only weights to `KKT_TOL`. Tested in
  `tests/test_optimize.py`, together with its negative test that doubling λ breaks it.
- **T8.2 An elementwise check.** S̃ is compared entry by entry against its definition, as well as
  through an optimizer. *Catches:* the omission the 2019 erratum corrects, which is invisible to
  any argmin-based check because an added c·11ᵀ shifts every fully invested portfolio equally.
- **T8.3 Three named quantities, and an identity.** Per rebalance: the estimator's own move, the
  constraint's move, and the total, with total = estimator + constraint gated to 1e-12. On the
  sample-covariance row the estimator's move is zero, so constraint and total must agree exactly;
  that row is the anchor of the decomposition. **The headline is the constraint's own move.**
- **T8.4 The capped case stays refused.** `require_uncapped` raises on any active cap, in either
  sign, comparing the absolute multiplier, and the four-term form is not implemented. The guard
  stays until that form exists; removing it is part of implementing the form, whose oracle is
  elementwise because a GMV round-trip is blind to the fourth term: a problem with p ≈ 5 and a cap
  low enough that at least two upper bounds and one non-negativity constraint bind, both sets
  asserted non-empty; λ and δ from the solver, with complementary slackness checked first, so that
  a mis-signed or mis-ordered multiplier fails there; each of the four terms assembled separately
  and compared with Jagannathan, Ma and Zhang (2019), eq. (10), entry by entry, to solver
  tolerance, since a sign error in the second term and a matching one in the fourth cancel in the
  sum; and only then the GMV round-trip, as a consistency check. *Catches:* the two-term formula
  applied under a cap.
- **T8.5 The intensity definition is fixed before any run.** The projection of 9.10, its anchor
  matrix, and both shrinkage targets built from the sample covariance. Values outside [0, 1] are
  REPORTED as they are, with their frequency. *Catches:* a definition chosen once the numbers are
  visible.
- **T8.6 Nothing gates the comparison's direction.** No criterion requires the implied intensity to
  be near, above or below the explicit one. Months are summarised by median and interquartile
  range.

### T9. The remaining estimators (`src/covest/estimators.py`)

GATED:

- **T9.1 `lw_const_corr` against an independent reference** (the Wolf-lab `covShrinkage` code,
  vendored into the test folder with its licence notice) plus one hand-computed fixture.
- **T9.2 It differs from `lw_identity` on the same input.** *Catches:* confusing the two 2004
  papers, the most likely error in this repository.
- **T9.3 `oas` from the published formula**, with `sklearn.covariance.OAS` as a check on the part
  the two share and a hand fixture pinning the part where they differ. *Catches:* shipping the
  library's simplified variant, which differs at small p.
- **T9.4 The estimator contract is unchanged.** Each takes the array handed to it, divisor n, no
  centring of its own, matching A3 and T4's hand fixtures.
- **T9.5 Degenerate inputs** (zero dispersion, p = 1, a single observation) return the documented
  value or raise, each with a test.

REPORTED: each estimator's intensity per rebalance, for T8.

### Scope decisions for the comparisons

1. **One comparison table per deliverable**, two in total: one for the backtest's metrics and one
   for the extension's intensity. Their scope is fixed here and may not grow a column later.
2. **The 4×2 attribution table** is four input matrices (sample, LW-identity, constant-correlation,
   OAS) by two shrinkage targets (identity, constant-correlation). Cells measuring a matrix against
   a mismatched target are flagged off-target and are not read as comparable.
3. **The earlier-start sensitivity run is declined.** It would recover the 1973-75 recession by
   starting in 1963-07 with 47 industries. The target is the method, and the backtest is
   infrastructure that carries no evidence about estimator correctness, so a second sample period
   adds a moving part without evidential value. The 1973-75 exclusion is a stated limitation; the
   run is future work.

---

## 9. Operational specification for T7 and T8

Section 8 governs intent and scope; this section governs mechanics.

### 9.0 Scope decisions

- **D1 One universe: the 49 industries.** The 100 size/book-to-market portfolios are **de-scoped**,
  for the reason of section 8, scope decision 3: their grid never completes (section 7), so the
  universe's size changes month to month, and T7.6's turnover identities assume a fixed asset set.
  This answers the question T5.6 leaves to T7. It is future work.
- **D2 The strategy set is 4 × 2, plus a reference row.**
- **D3 Regimes run on the market series with NBER declined.** `french.py` provides a market-return
  loader (9.11); R1, R2a, R2b and R4 below are computed; R3 (NBER) is future work, since it needs a
  fourth vintage file and a new data dependency.

### 9.1 The run matrix

One universe (49 industries), two variants, nine strategy rows, monthly rebalance, hold one month.
`variant ∈ {centred, uncentred}`, spelled with those words in every file, never `V1`/`V2`. Both
variants write full per-date rows and per-asset rows (9.7); "one comparison table" governs what is
*reported*.

### 9.2 The window, and admission

An asset is admissible at *t* only if all 120 window months **and** its month-*t* return are
present, and its window variance is positive. The month-*t* condition gives T7.4's "no return is
NaN" gate its mechanism, since an asset can have a complete window and a missing month-*t* return.
Positive means above the magnitude-relative floor `(64·eps·max|x|)²`: `pandas.var` returns ~5e-35
on an exactly constant column, which a bare `> 0` test admits. A month whose `RF_t` is missing is
admitted for nothing and listed by name. `P_MIN = 3`, a package-wide named constant. Pandas'
pairwise-complete `.cov()` is forbidden anywhere in the engine.

### 9.3 Strategies, and the declared set

    ESTIMATORS  = (sample, lw_identity, lw_const_corr, oas)
    CONSTRAINTS = (unconstrained, long_only)
    DECLARED    = ESTIMATORS x CONSTRAINTS, plus one reference row, equal_weight

Nine rows. `equal_weight` is 1/N over exactly the `p_t` admitted columns. Its turnover is
non-zero, because it drifts.

`unconstrained` is `optimize.gmv_closed_form`; `long_only` is `optimize.gmv_long_only`. T7.7's
long-only invariants bind on long-only rows only. Unconstrained rows carry the budget tolerance of
T6.1, 1e-12, and no sign bound; their gross leverage is reported and not gated (9.6).

### 9.4 Metrics, every formula

On simple net decimal returns, weights held one month, no transaction costs:

    r_t              = w_t' R_t
    excess_t         = r_t - RF_t                     RF dated by its accrual month
    sd_ann_excess    = sd(excess, ddof=1) * sqrt(12)
    sd_ann_net       = sd(r, ddof=1) * sqrt(12)
    sharpe_ann       = mean(excess) / sd(excess, ddof=1) * sqrt(12)

Both standard deviations are reported. T7.6's identity
`sharpe_ann * sd_ann_excess == 12 * mean(excess)` holds by construction and fails if the mean is
annualised by √12 or if numerator and denominator are on different bases.

### 9.5 Turnover

    w_minus_t,i  = w_{t-1},i * (1 + R_{t-1},i) / (1 + r_{t-1})
    turnover_t   = 0.5 * sum_i | w_t,i - w_minus_t,i |

Reported as the mean over `n_dates - 1`, the first rebalance excluded. Weights are aligned on the
**union** of the two months' asset sets, missing entries zero, so an asset admitted at *t−1* but
not at *t* contributes its full drifted weight. `r_{t-1} <= -1` **raises**: for a fully invested
portfolio Σⱼwⱼ(1+Rⱼ) = 1 + r, so a non-positive denominator is a −100% portfolio return, reachable
on unconstrained rows. No cumulative-wealth curve is produced.

Three hand fixtures gate it: buy-and-hold gives exactly 0; 1/N has a closed form; an asset present
at *t−1* and absent at *t* contributes its full drifted weight.

### 9.6 Weight and conditioning invariants

- Long-only: `sum(w) == 1` within `KKT_TOL`, `min(w) >= -KKT_TOL`, and
  `sum(|w|) <= 1 + (2p+1) * KKT_TOL`, the 2p+1 measured (9.12 item 4). The bound is near 1
  because long-only weights are non-negative and sum to one.
- Unconstrained: `sum(w) == 1` within 1e-12. **Gross leverage is reported, never gated**: the
  unconstrained minimum-variance portfolio's leverage is unbounded by construction, and its
  extremes are the Jagannathan-Ma phenomenon under study.
- One `np.linalg.eigvalsh` per matrix handed to the optimizer yields λ_min, λ_max, κ; no
  `np.linalg.cond`, no ridge, no `pinv`. **λ_min > 0 is gated before κ is recorded**, and a
  non-positive λ_min raises with the failure payload. This is T6.6's explicit guard, **scoped to
  what the engine hands the optimizer**; it does not apply to T8.1's round trip, whose Σ̃ is
  indefinite by construction.
- κ equals `simulation.condition_number` at three pinned rebalances.

Five weight diagnostics are reported: max weight, min weight, gross leverage, short weight, and
the count of non-zero weights.

### 9.7 Output files, and serialisation

Key tuple, declared once here: `(universe, variant, estimator, constraint, date[, asset])`.

    data/derived/backtest_per_date.csv         one row per key without asset
    data/derived/backtest_per_asset.csv.gz     one row per key with asset, long-only rows
    data/derived/backtest_metrics.csv          the headline table
    data/derived/backtest_skipped.csv          every skipped month with its reason
    data/derived/regimes.csv                   written by its own script, before any metric
    data/derived/backtest_regime_metrics.csv   regime-conditioned metrics, by covest.report (9.9)
    data/derived/backtest_comparison.csv       the one sensitivity table, by covest.report (9.9)
    data/derived/backtest.sidecar.json         provenance

The per-date table carries, besides each row's metrics, the estimator's returned intensity, the
non-degeneracy quantity, `nu` and the window SHA-256, and is keyed identically to the per-asset
file, so the join is exact. Per-asset rows are written for long-only rows only, the rows T8 reads.
With those four fields on every per-asset row and unconstrained rows written per asset, the output
measures **53.9 MB per variant** on the real span, 108 MB for both, 16 MB of it the 64-character
hash repeated 49 times per key; the layout above measures 2.05 MB per variant for the per-date
table, plain, and 11.9 MB per variant for the per-asset file, 2.8 MB gzipped.

`backtest_skipped.csv` has three reasons: a missing risk-free rate at t, a missing risk-free rate
inside the window, and too few admissible columns. A failed solve aborts the run (T6.6). The
recorded run skipped no month: `n_skipped` is 0 in `backtest.sidecar.json`, and the CSV holds
only its header.

Serialisation, for T7.8's byte-identity gate: the pair `float_format="%.16e"` on write and
`float_precision="round_trip"` on read, which `backtest.read_csv` supplies, gives an exact
IEEE-754 round-trip. `%.16e` writes 17 significant digits, which pandas' default parser and its
`"high"` parser both read lossily at the 17th. Explicit column order, row order by sort on the key
tuple, `\n` line terminator, no index, no timestamp. Both variants live in one file each, keyed by
the `variant` column, so the sort on the key tuple orders them. `backtest_per_asset.csv.gz` is
gzipped with `mtime=0`, which is byte-deterministic.

Byte-identity holds on the platform that wrote the files: `requirements-lock.txt` pins Python
packages, not the CPU or the BLAS build; the stored bytes were written on darwin/arm64, and CI
runs linux/x86_64. Off-platform there are two mechanisms. The `equal_weight` row uses w = 1/49
with no solver, and its first return differs by 7e-18 on 2.2e-02, one bit of arithmetic. The QP
rows, the larger mechanism, differ by up to **5.4e-12 absolute**, roughly 1e8 ulps: CLARABEL
converges to a slightly different point, as an iterative solver with `tol_gap_abs = 1e-13` does
across BLAS builds. **The window SHA-256s are identical across platforms**, so the inputs agree
exactly and every difference is downstream of the solve. T7.8's off-platform `atol = 1e-9`, set by
the solver's accuracy, is three orders above the observed deviation and seven below a monthly
return, so the gate still fails on any real change. `backtest.sidecar.json` records the generating
platform, which tells the test which half of T7.8 applies.

The sidecar JSON carries the exact INFRASTRUCTURE sentence, the vintage SHA-256s, the variant, the
span, the strategy set and the settings constant. Every reported metric is computed from the
stored per-date table by a separate function, after the run.

### 9.8 The per-asset file, and its write-time gates

Per key plus `asset`, long-only rows only: `w`, `lam`, the `active` flag and `w_upper`. The
estimator's returned intensity, the non-degeneracy quantity, `nu` and the window SHA-256 are on the
per-date table (9.7).

**A row written without multipliers carries `lam` and `active` as null, never as zero.** Zeros would
be indistinguishable from a long-only row with nothing binding. No unconstrained row is written per
asset, so no such row exists.

Gated at write time, long-only rows only:

- `len(lam) == len(w) == p_t`, on one shared asset order;
- `max_i |lam_i * w_i| <= KKT_TOL` and `min_i lam_i >= -KKT_TOL`;
- `w_upper is None`, always, per T8.4;
- the non-degeneracy quantity is positive **and persisted**: `d2 > 0` for the identity target,
  `gamma_hat = ||F - S||^2 > 0` for the constant-correlation target. It is persisted so that T8
  reads degeneracy from it, since this γ̂ sits at ~1e-33 at p = 2 (section 7);
- λ and ν in the data's own units, so that the S̃ of Jagannathan & Ma (2003, Proposition 1,
  p. 1655) stays dimensionally S under the optimizer's rescaled solve.

**`active == {i : w_i <= KKT_TOL}`, read from the weights and checked against the persisted `w`,
never from λ.** Defining it from λ would make "λ ≈ 0 off the active set" true by construction, and
a permuted λ would pass.

The window hash lets T8 prove it rebuilt S from the array the QP solved, without re-solving.

### 9.9 Regimes

Masks are functions of the market series alone. `experiments/run_regimes.py` writes
`data/derived/regimes.csv`, and the labels were fixed before any backtest metric was computed. The
regime module imports no `covest` strategy module; `covest.backtest` neither imports it nor reads
`regimes.csv`.

Frozen here, on `Mkt-RF`:

- **R1 high trailing volatility.** `s_12(t) >= 1.5 * s_120(t)`, trailing 12- and 120-month standard
  deviations, `ddof=1`, both ending at *t−1*. 1.25 and 2.0 are also reported as sensitivity.
- **R2a a severe single month.** `Mkt-RF_t <= -0.10`.
- **R2b the tail, computed not chosen.** `Mkt-RF_t <= c5`, the ⌊0.05·n_ref⌋-th smallest `Mkt-RF`
  over a span computed from `data/vintage/` alone, recorded in `regimes.sidecar.json`; ties by `<=`,
  which is negative-tested.
- **R4 calm** is the conjunction of the negations of R1, R2a and R2b.
- **R3 NBER recession months: declined** (D3). Supplying it needs a fourth vintage file with its
  own URL, date and SHA-256, plus the peak+1 to trough convention and its two hand-tested cycles.

Gated: on admitted months, calm ∪ the stress masks covers all of them and calm ∩ them is empty.
`regimes.partition_holds` checks this before `run_regimes.py` may write `regimes.csv`, and is
negative-tested. `comparison_admissible = (n_months >= 24)` per (variant, subset), and nothing is
ranked where it is False. R2a, R2b and R1 are ex post and reporting only.

Measured on this vintage: R2a is **nested inside R2b**, since the computed tail threshold
c5 = −0.0794 lies above the frozen −0.10, so the stress union is R1 ∪ R2b and the two loss rules
are not independent regimes. A test asserts the ordering, so that a vintage moving c5 below −0.10
cannot flip it silently. Inside the evaluation span both loss subsets fall **below the 24-month
floor**, at 10 and 22 months, because the earlier crashes lie before 1979-07. Over the **1081
labelled months** (1936-07 onward), which `regimes.summary()` reports since it filters on
`labelled`, the counts are 19 and 40; over the full 1201-month series they are **34 and 60**. On
the reported span the regime comparison is therefore high-volatility against calm, 53 months
against 490, and the two loss subsets are only described.

The regime-conditioned metrics and the sensitivity table are produced by `covest.report`,
downstream of both the engine and the labeller, because the isolation rules above forbid each of
those two modules from importing the other. It writes `data/derived/backtest_regime_metrics.csv`
and `data/derived/backtest_comparison.csv` (9.7).

### 9.10 The extension's algebra: T8.5's projection

With S the sample covariance of the window, Σ̂ the estimator's matrix, Σ̃ = Σ̂ − (λ1ᵗ + 1λᵗ), T a
target, and **D = T − S the shrinkage direction, anchored at S on every row** so that rows are
comparable. ⟨·,·⟩ is the (1/p)-normalised inner product of report/algebra.md section 1; the 1/p
cancels in every ρ.

    rho_input       = <Sigma_hat - S, D> / ||D||^2
    rho_constraint  = <Sigma_tilde - Sigma_hat, D> / ||D||^2
    rho_total       = <Sigma_tilde - S, D> / ||D||^2
    residual_total  = ||Sigma_tilde - S - rho_total * D||^2 / ||Sigma_tilde - S||^2
    residual_input  = ||Sigma_hat - S - rho_input * D||^2 / ||Sigma_hat - S||^2
    cos_theta       = <Sigma_tilde - S, D> / (||Sigma_tilde - S|| * ||D||)

Targets: `m*I` with `m = tr(S)/p`, and F from the estimator's **own** exported
`const_corr_target(X)`, so r̄ has one implementation.

**A marginal reading also exists**, a line starting at the already-shrunk Σ̂. It answers "what did
the constraint add to *this* matrix", but uses a different line per row, so its cells are not
comparable across rows. It is computed and reported beside the others; the headline stays the
S-anchored `rho_constraint` (9.12 item 5).

T8.3's identities:

1. `rho_total == rho_input + rho_constraint`, every row, to 1e-12;
2. `residual_total == 1 - cos_theta^2`, except where the displacement Σ̃ − S is exactly zero while
   ‖D‖² > 0, where the residual is 0.0 and cos θ is nan;
3. `rho_input((1-r)S + rT) == r` for `r ∈ {0, 0.25, 1, 1.4, -0.3}`;
4. `rho_input(S) == 0` and `rho_input(T) == 1`, exactly;
5. on fixtures, λ = 0 gives `rho_constraint` exactly 0.0, and it is linear in λ;
6. agreement with the closed form `rho_constraint = 2 * 1'(S - T) lam / (p * ||D||^2)` of
   report/algebra.md section 2;
7. scaling S, Σ̂, T **and** λ together leaves every ρ fixed; scaling without λ moves
   `rho_constraint` by exactly 1/c;
8. adding `c * 11'` to Σ̃ moves `rho_constraint`, so the argmin-blind fourth term of
   Jagannathan, Ma and Zhang (2019), eq. (10), is visible here;
9. on the F line `F_ii == S_ii`, so with- and without-diagonal agree to 1e-15 relative, not
   bit-identically.

Undefined-value conventions: `||D||^2 == 0` (degenerate target) is reported as null; an empty
active set with λ exactly zero gives `rho_constraint == 0.0` exactly, while on a CLARABEL solve
with an interior optimum the duals come back at ~1e-14 and `rho_constraint` is zero only to that
level; values outside [0, 1] are reported as they are, with their frequency.

### 9.11 Interfaces the specification requires

- `french.py`: a market-return loader for `Mkt-RF`, from the factors file of the recorded vintage,
  hashed under T5.1. Nothing else in the loader depends on it.
- `estimators.py`: exports `const_corr_target(X) -> (F, r_bar)`, and `lw_const_corr` is built on
  it, so that patching the target moves the estimator. A test asserts that link.
- `backtest.py`: `run_backtest(data, ...)` takes the panel, since T7.1 calls
  `run_backtest(data.loc[:t])`. It exports the one window builder (excess → centre → hash) and its
  hashing function, which the extension calls for its windows, so centring has one implementation.
- `implied.py`: `implied_covariance(Sigma_hat, lam, active, w, delta)` with `w` **required**, and
  `implied_intensities(Sigma_tilde, Sigma_hat, S, target)` returning the three ρ, both residuals
  and cos θ; it takes Σ̂ because `rho_input` and `rho_constraint` need it.
- Two static checkers, negative-tested: `tools/check_centring.py` (T7.3) and
  `tools/check_no_ranking.py` (T7.10).

### 9.12 Judgement calls

1. **Admission requires the month-*t* return as well as a complete window** (C3, 9.2). This
   changes which months are admitted, relative to a window-only rule.
2. **The stress regimes are the frozen single-month market-return thresholds R2a and R2b, not
   drawdowns.** They carry pre-registered numbers; a peak-to-trough drawdown rule would need a
   threshold chosen after the data was visible.
3. **`universe` stays in the key tuple** though D1 leaves it with one value, so that adding the
   second universe later cannot change the schema of stored files.
4. **The gross-leverage bound is 1 + (2p+1)·KKT_TOL**, from the measurement that a conforming solve
   breaks the tighter 2p bound at p = 49. If T7 fails on it, the failure is diagnosed and the
   tolerance is not loosened.
5. **The marginal intensity is computed and reported, not gated** (9.10), and the headline stays
   S-anchored. This choice can move the headline by a factor.

### 9.13 Excluded deliberately

The 100-portfolio universe and its p/n claim (D1); R3 and its NBER file (D3); the between-strategy
standard-error yardstick, for which no method exists, so T7.11's "names its standard error" is
scoped to the within-subset standard error of the mean; the golden-fixture and sub-span-invariance
determinism criteria, which T7.8's byte-identity gate subsumes; the real-window estimator oracle at
every rebalance, which duplicates T9's unit-level gates at much greater cost.

### 9.14 The extension's outcome

The decomposition identity of T8.3 holds to 1.7e-16 across all 9040 extension rows.

For the two estimators whose own target is the identity, `lw_identity` and `oas`, the constraint
imposes **2.5x and 5.8x** the shrinkage they choose, as a ratio of medians (2.3x and 3.8x on
remainders, 10.1), and its implied
shrinkage is specifically identity-like. Results are reported against both targets with
off-target cells flagged (section 8, scope decision 2), as medians with interquartile ranges
(T8.6), with the centring variant named. Against the identity, centred, the ratio of medians in the
stored `extension_summary.csv` runs 2.50x to 14.59x, and the median of per-month ratios in
`extension_per_date.csv` 2.78x to 13.72x. The upper end is the off-target cell of the
constant-correlation row against the identity, whose ρ_input of 0.013 is a near-zero denominator by
construction: 97% of that estimator's move is perpendicular to the identity line. Against its own
target the same constraint contributes a median of **−0.009**.

Most of the identity coefficient is a uniform shift that leaves every fully invested
minimum-variance portfolio unchanged (section 10), and section 10.1 compares the constraint with
the estimators on like quantities. Rule M10 and the reading rules of 10.1 govern how the figures
above are quoted.

---

## 10. The constraint's coefficient by asset

Pre-registered: this section and report/algebra.md section 3 were fixed before any quantity they
define was computed.

**The question.** Against the identity the constraint's median coefficient is 0.17 to 0.19 on the
sample-covariance row and the matched rows, with 8% to 12% of the total move off the line; against
the constant correlation 85% to 99% of the move is off the line (9.14, `extension_summary.csv`). By
the closed form of report/algebra.md section 2, ρ_constraint sees the multipliers only through the
row sums of S − T. Which industries carry the coefficient, how much of it is the uniform part of the
constraint's move, and why does one line describe the move and the other not?

**Inputs.** Nothing is re-solved: multipliers and weights come from the stored
`backtest_per_asset.csv.gz`, and the coefficient, ‖D‖² and cos θ from the stored
`extension_per_date.csv`. S and both targets are rebuilt per rebalance as `run_extension.py`
rebuilds them, through the engine's window builder, with every window's hash checked against the
stored one. The grid is `extension_per_date.csv`'s: the 49 industries, long-only, both centring
variants, the four input matrices, both targets and all 565 months, 9,040 rows.

**Solver residue.** `implied_covariance` admits |λᵢ| ≤ `ACTIVE_TOL` on held assets, and the
stored λ carries residue there. It is used as stored, so that the contributions add up to the
stored coefficient; the held assets' total is reported as `rho_held`. Signs and concentration
are stated over the active set, read from the weights (9.8).

**Per row** (`mechanism_per_date.csv`; every formula is in report/algebra.md section 3):

1. `rho_constraint_sum`, the sum of the contributions cᵢ = 2λᵢgᵢ/(p‖D‖²), where g = (S − T)1.
2. `rho_level` and `rho_shape`, the coefficients of the uniform part −2λ̄·11ᵗ of the constraint's
   move and of the remainder, which sum to `rho_constraint_sum`. The uniform part leaves every fully
   invested minimum-variance portfolio unchanged; adding c·11ᵗ to Σ̃ moves `rho_level` only.
3. `rho_held`, the sum of the contributions of held assets.
4. `concordance`, |Σ cᵢ| / Σ |cᵢ| over the active set: 1 when every active contribution has one
   sign, near 0 when they cancel.
5. `n_effective`, (Σ |cᵢ|)² / Σ cᵢ² over the active set.
6. `n_active_negative_row_sum`, the number of active assets with gᵢ < 0.
7. `share_v`, the share of ‖D‖² in the subspace V = {a1ᵗ + 1aᵗ}, which holds the constraint's move
   for every λ, capped or not. It belongs to the window and the target and bounds cos²θ for every
   multiplier vector.
8. `aim`, the cosine between the constraint's move and the projection of D onto V, **on the
   sample-covariance row only**, where the constraint's move is Σ̃ − S and cos θ = aim·√share_v is
   an identity against the stored `cos_theta`. On other rows the product is the cosine of the
   constraint's own move, whose residual is not reported, so `aim` is not computed there.

Contributions are summed in the persisted, alphabetical asset order, so that CI's recomputation
repeats every rounding; the window's column order differs by rounding only, most where the uniform
part and the remainder nearly cancel.

**Per asset, over the 565 months** (`mechanism_by_asset.csv`): months active; the mean contribution
over all months, held months contributing their residue, so that the 49 means sum to the mean of
`rho_constraint_sum`; the median row sum; the median multiplier over active months; the months with
a negative row sum.

**Summary** (`mechanism_summary.csv`, by variant, input matrix and target): the means of
`rho_constraint_sum`, `rho_level` and `rho_shape`; the medians and interquartile ranges of
`rho_level`, `rho_shape` and `concordance`; the median of `n_effective`; the number of months in
which any active asset has a negative row sum; the largest |`rho_held`|; against the identity only,
`level_share`, the mean of `rho_level` over the mean of `rho_constraint_sum`, a ratio of pooled
means and not a median of monthly ratios (9.14); on the sample-covariance rows, the medians and
interquartile ranges of `share_v` and `aim`. `level_share` is not formed against the constant
correlation, where the matched row's coefficient has a median of −0.009 (9.14).

**Files and figure.** `mechanism_row_sums.csv.gz`, g per universe, variant, date, target and asset,
gzipped with mtime 0; `mechanism_per_date.csv`; `mechanism_by_asset.csv`; `mechanism_summary.csv`.
All four are written by `experiments/run_mechanism.py` with 9.7's serialisation pair, and the
algebra lives in `src/covest/mechanism.py`. The row sums are persisted so that CI can recompute
every column of the other three files from stored files, without French's data. One figure,
`figures/mechanism.png` from `figures/plot_mechanism.py`, reads only these files: `rho_level` and
`rho_shape` per month on the centred sample-covariance row against the identity, and each
industry's mean contribution on the same row.

GATED. The script refuses to write on any failure, and the tests check the stored files:

- **M1** `rho_constraint_sum` agrees with the stored `rho_constraint` to within 1e-10·Σᵢ|cᵢ| on
  every row. The two sum the same quantity over 49 terms and over 2,401; a wrong factor, a wrong
  target or a misaligned asset order is an error of order one. *Catches:* multipliers attached to
  the wrong industries, which no total over assets can reveal.
- **M2** The rebuilt ‖D‖² equals the stored `d2` to 1e-14 relative, and every rebuilt window's
  hash equals the stored one. *Catches:* an S or a T other than the ones section 9 measured.
- **M3** On every row the row sums of D − P_V(D) vanish to 1e-12 relative to max|gᵢ|, and `share_v`
  from its closed form equals ‖P_V(D)‖²/‖D‖² from the explicitly assembled projection to 1e-12,
  relative to the explicit form. On the sample-covariance rows |aim·√share_v − cos_theta| ≤ 1e-10
  against the stored `cos_theta`. Because `aim` divides by √share_v, which cancels in
  aim·√share_v, this last clause checks λᵗg, ‖Δ‖ and ‖D‖² only; `share_v` is checked by the
  projection clause, by M4, and by a second route through the projection coefficients a, which also
  asserts 0 < share_v ≤ 1.
- **M4** On synthetic fixtures, absolutely, on coefficients between about 5e-5 and 1: `rho_level`
  and `rho_shape` equal the explicit projections onto D of −2λ̄·11ᵗ and of the remainder, to 1e-12;
  adding c·11ᵗ to Σ̃ moves `rho_level` and leaves `rho_shape` fixed to 1e-12; `share_v` equals a
  least-squares projection onto V built from its p basis matrices, to 1e-12; it is 1 for D in V and
  1/p for D = I; and cos²θ ≤ `share_v` for random multiplier vectors.
- **M5** The 49 mean contributions sum to the mean of `rho_constraint_sum` to 1e-12 relative.
- **M6** Without French's data, every column of the three uncompressed tables is recomputed from
  `mechanism_row_sums.csv.gz`, `backtest_per_asset.csv.gz` and `extension_per_date.csv` and agrees
  with the stored files to 1e-12 relative. This is the check CI runs. The recomputation through
  the script's own functions checks determinism; five vintage-free tests check correctness by
  recomputing every column of the three tables without the script's functions, joining the
  stored inputs by industry name, with a negative control for shifted industry labels.
- **M7** With French's data, a rerun writes all four files byte for byte (T7.8).
- **Negative tests.** A permutation of λ within one month fails M1; dropping the factor 2 fails M1;
  a `share_v` missing its (1ᵗg)² term fails M3.

REPORTED, never gated, with the reading each result receives:

- **M8 The headline row** is the centred sample-covariance row, the constraint alone (T8.3's
  anchor). The matched rows, `lw_identity` and `oas` against the identity and `lw_const_corr`
  against the constant correlation, are reported beside it. Off-target cells are computed so that
  the grid is complete and are not read (section 8, scope decision 2). The uncentred variant gets
  one comparison line per headline number (C1).
- **M9 A prediction.** Against the identity, gᵢ is p times industry i's covariance with the equally
  weighted portfolio less the average variance, which for industries this positively correlated
  should be positive throughout. Predicted: on the centred sample-covariance row no active industry
  has a negative row sum in any of the 565 months, so every active contribution is non-negative up
  to solver precision and `concordance` is 1 to the same precision. If the prediction fails, the
  months and industries are listed, and the explanation that every binding industry pushes the
  matrix toward the identity is restated with its measured frequency.
- **M10 The uniform part.** No prediction. If `level_share` exceeds one half on the centred
  sample-covariance row against the identity, or on a matched row against the identity, every
  sentence that quotes that row's coefficient, the comparison with the estimators' own intensities
  included (9.14: 2.5x and 5.8x), states beside it that most of the coefficient is carried by a
  uniform shift that leaves every fully invested minimum-variance portfolio unchanged, and quotes
  that row's median `rho_shape`. Otherwise the split is reported in the mechanism text only.
- **M11 The constant-correlation line.** On the centred sample-covariance row cos²θ =
  aim²·`share_v`. The reading names the factor with the smaller median, `share_v` or aim², as the
  main reason that line misses the constraint's move, and quotes both. The explanation that the
  contributions cancel on that line is kept if the median `concordance` on that row is below 0.5
  and withdrawn otherwise.
- **M12 The industries.** No prediction. The ten industries with the largest mean contribution on
  the centred sample-covariance row against the identity are listed with their months active.

The mechanism text, `report/mechanism.md`, is written from the stored tables.

**Gates as run.** M1 5.6e-16 of Σᵢ|cᵢ|; M2 exact, all 1,130 window hashes equal; M3 4.4e-16 on the
row sums of D − P_V(D), 1.0e-15 between the two forms of `share_v`, 5.6e-16 against `cos_theta`; M5
6.0e-16; M6 byte-identical; M7 byte for byte on Darwin arm64, the platform `backtest.sidecar.json`
records.

**Outcomes against the reading rules** (`mechanism_summary.csv`, centred):

- **M9 holds.** No industry has a negative row sum against the identity in any month, whether its
  constraint binds or not, and `concordance` is 1 at the median and both quartiles on the
  sample-covariance row and the two matched rows against the identity.
- **M10 applies.** `level_share` is 0.838 on the sample-covariance row and 0.823 and 0.830 on the
  `lw_identity` and `oas` rows; the medians of `rho_shape` there are 0.030, 0.029 and 0.029.
- **M11.** The median `share_v` is 0.757 against a median `aim` of 0.128, so the aim is named. The
  median `concordance` is 0.437, so the explanation that the contributions cancel is kept.
- **M12.** The ten industries are listed in `report/mechanism.md`.

### 10.1 The same split on the estimators' own shrinkage

This subsection, with the part of report/algebra.md section 3 on the uniform share of the line
itself, was specified after the tables of section 10 existed and after the quantities below had
been computed once and seen.

**Why the split is needed.** M10 quotes the constraint's remainder, `rho_shape`, beside the
estimators' own intensities, which are whole coefficients. An estimator whose target is the
identity moves its matrix along D = mI − S, which has a component along 11ᵗ, so its own move also
has a uniform part. Section 10 removes that part from the constraint's side only; set beside the
whole intensity, the remainder suggests, without support, that the constraint's implied shrinkage
falls below the estimator's own once the uniform part is set aside.

**Scope.** The identity line and its two matched rows, `lw_identity` and `oas`, both centring
variants, 565 months: 2,260 rows. Nothing is formed against the constant correlation, where M10 does
not apply and `level_share` is not formed either.

**Inputs.** Stored files only: `mechanism_row_sums.csv.gz`, `mechanism_per_date.csv` and
`extension_per_date.csv`.

**Per row** (`mechanism_own_per_date.csv`; every formula is in report/algebra.md section 3, under
the uniform share of the line itself):

1. `uniform_share_target`, u, the share of ‖D‖² lying along 11ᵗ. It belongs to the window and the
   target.
2. `rho_input`, the estimator's own coefficient as stored, and its two parts: `rho_input_level`,
   ρ_input·u, and `rho_input_shape`, ρ_input·(1 − u).
3. `rho_constraint`, `rho_level` and `rho_shape` as stored, repeated so that a row can be read on
   its own.
4. `ratio_whole`, `rho_constraint` over `rho_input`, and `ratio_shape`, `rho_shape` over
   `rho_input_shape`. `ratio_whole` divides section 9's stored `rho_constraint`, while
   `rho_level` and `rho_shape` sum to `rho_constraint_sum`, so the ratio identity of
   report/algebra.md section 3 holds to M1's tolerance. No check relies on it.

**Summary** (`mechanism_own_summary.csv`, by variant, input matrix and target): the months; the
median, quartiles, minimum and maximum of `uniform_share_target`; `own_level_share`, the mean of
`rho_input_level` over the mean of `rho_input`, a ratio of pooled means like `level_share`; the
medians and quartiles of `rho_input_shape`, `ratio_whole` and `ratio_shape`;
`ratio_of_medians_whole`, the median of `rho_constraint` over the median of `rho_input`, which is
the form of 9.14's 2.5x and 5.8x; `ratio_of_medians_shape`, the median of `rho_shape` over the
median of `rho_input_shape`; the number of months with `ratio_shape` strictly above 1; and the
number with `ratio_shape` below `ratio_whole`.

**Files.** Both are written by `experiments/run_mechanism_own.py` with 9.7's serialisation pair, and
the algebra is in `src/covest/mechanism.py`. The script reads stored tables only, so CI can run
it whole. It does not write section 10's four tables or its figure.

**Checks.** The script refuses to write on a failure of U1, U2 or U3, and the tests check the
stored files:

- **U1** `d2` is one value per universe, variant, date and target across the four input matrices,
  exactly. *Catches:* a ‖D‖² that belongs to another row's matrix.
- **U2** On all 2,260 rows the stored `residual_input` is at most 1e-20, and `rho_input` equals
  the stored `explicit_intensity` to 1e-12, relative to `explicit_intensity`. *Catches:* an
  estimator whose own move does not lie on the line, for which ρ_input·u would not be the
  coefficient of its uniform part.
- **U3** 0 < u ≤ `share_v` of the same window, to 1e-12 relative to `share_v`, since 11ᵗ lies in V.
- **U4** u agrees to 1e-9 relative with a second route that does not read the row sums:
  ρ_level²·‖D‖²/(4·λ̄²·p), from the stored `rho_level` and `d2` and from the multipliers of
  `backtest_per_asset.csv.gz`. *Catches:* a wrong power of p, a mean taken for a sum, and row sums
  joined to the wrong window or target.
- **U5** On synthetic fixtures: u equals ‖P(D)‖²/‖D‖² for the explicitly assembled projection P onto
  11ᵗ, to 1e-12; it is 1 for D = 11ᵗ and 1/p for D = I; for Σ̂ = S + ρD the explicit projections
  onto D of the uniform part of Σ̂ − S and of the rest are ρu and ρ(1 − u), to 1e-12; and Σ̂ less
  the uniform part of its move has the fully invested minimum-variance weights of Σ̂, to 1e-10.
- **U6** The tests recompute every column of both tables by joining the stored inputs by key,
  without the script's functions, and agree to 1e-12 relative; two runs of the script write the same
  bytes.
- **Negative tests.** u with p² in place of p³ fails U3, and row sums taken from the other target
  fail U4.

**How the result is read**, wherever it is quoted. No prediction is made.

- M10 stands as written.
- A sentence that sets the constraint's remainder beside an estimator's own intensity also quotes
  that estimator's own remainder, the median of `rho_input_shape`, or a ratio formed on the two
  remainders.
- No sentence states or implies, from the constraint's remainder and an estimator's whole intensity,
  that the constraint's implied shrinkage is below the estimator's own.
- Beside 9.14's 2.5x and 5.8x, which are ratios of whole coefficients, `ratio_of_medians_shape` is
  quoted, and the median of `ratio_shape` as well where the two differ in the first decimal.
- Neither remainder is offered as the true shrinkage: a positive multiple of a covariance matrix
  also leaves minimum-variance weights unchanged, and neither remainder removes that freedom.

**Checks as run.** U1 exact, on every window and both targets. U2: `residual_input` at most
3.9e-30, and `rho_input` within 4.1e-15 of `explicit_intensity`. U3 holds on every row, with u never
within 6.8% of `share_v`. U4 1.2e-15 over 9,040 comparisons, each of the 2,260 rows against the
multipliers of all four input matrices of its window. U5 and U6 pass, and a rerun writes both tables
byte for byte.

**Outcomes** (`mechanism_own_summary.csv`, centred, `lw_identity` then `oas`):

- **The line itself is mostly uniform.** The median of u is 0.785, with quartiles of 0.744 and 0.866
  and a range of 0.601 to 0.895; uncentred, the median is 0.794. Of the estimators' own mean
  intensities, 0.792 and 0.780 are a uniform shift (`own_level_share`), against 0.823 and 0.830 of
  the constraint's coefficient on the same rows (`level_share`).
- **The remainders.** The estimators' own have medians of 0.0122 and 0.0075, against the
  constraint's 0.029 on both rows.
- **The comparison on like quantities.** By ratio of medians the constraint's remainder is 2.3 and
  3.8 times the estimators' own, where 9.14's whole coefficients give 2.5 and 5.8. The median of the
  monthly ratio is 2.5 and 5.0 on remainders against 2.8 and 5.7 on whole coefficients. The
  constraint's remainder exceeds the estimator's own in 482 and 556 of the 565 months, and the ratio
  on remainders is the smaller of the two in 422 and 474 months. No month has a `ratio_shape` within
  1e-3 of 1, so the count above 1 does not turn on the strict inequality.
- **What it comes to.** The constraint's move is more uniform than the line in most months, so the
  comparison with the estimators weakens, by little on the `lw_identity` row and by about a third on
  the `oas` row by ratio of medians. It reverses on neither.

---

## 11. Errors found and corrected

The criteria carry only their final form. Each item states what was wrong, how it showed, and what
holds now.

1. **The α² convention (A1).** α² was first read as the log-normal's population variance, drawn
   fresh per replication, so the simulation ran at a random dispersion around the design value. It
   passed the sklearn oracle and the closed-form β² check; the central-design gate of T1 and T4
   missed the analytic 50% by +9.2 Monte-Carlo standard errors, stable across seeds and across
   1000, 5000 and 20000 replications. α² is now the realized dispersion, held exact per
   replication.
2. **Branch (i) of A1 described as settled.** The resolution of A1 was said to settle branch (i),
   fresh against fixed Σ, which no evidence distinguished; three of T3's pinned assertions then
   failed at small p, where the extreme eigenvalues, which μ and α² do not pin, decide. Branch (i)
   is open, and T3 is a partial reproduction.
3. **T2's overlay.** T2 asked for the printed curve digitised and overlaid, judged within
   Monte-Carlo bands, but its vertices lie between the labelled ticks, so the points would not
   correspond. T2's deliverable is the table at the nine labelled points, the left-end discrepancy
   stated as unresolved.
4. **The drawdown regime (T7.11).** T7.11 described its third stress regime as months inside a deep
   market drawdown, while the frozen rules R2a and R2b are single-month market-return thresholds.
   T7.11 now names the frozen rules, and no drawdown rule is used (9.12 item 2).
5. **Admission on the window alone (C3).** C3 first defined admissibility on the 120-month window
   alone, which left T7.4's no-NaN gate without a mechanism, since an asset can have a complete
   window and a missing month-t return. C3 now also requires the month-t return (9.2).
6. **"Positive variance" (C3).** Read as `> 0`, C3's positive window variance admits an exactly
   constant column, on which `pandas.var` returns about 5e-35; the engine applied a
   magnitude-relative floor the criterion did not state. C3 and 9.2 now state it.
7. **T7.1's NaN check.** T7.1 said that a NaN month-t return leaves w_t unchanged and makes the
   realised return NaN; with admission requiring that return, the asset is dropped and the return
   is never NaN (T7.4). T7.1 now states the perturbation form the test used, with the exclusion
   tested separately.
8. **The leverage bound on the wrong row (9.6).** 9.6 and 9.3 first bounded gross leverage on
   unconstrained rows, where correct solves would fail it, and left long-only rows unbounded; this
   was found before the engine ran. The bound now binds long-only rows; unconstrained leverage is
   reported and not gated.
9. **Byte-identity across platforms (T7.8).** T7.8 asked for byte-identical files "in the pinned
   environment", but the lock file pins Python packages, not the CPU or the BLAS build, and the
   check failed on CI's platform. A second failure traced the dominant difference to the QP rows,
   where the solver converges to a slightly different point (9.7). T7.8 now has two halves,
   byte-identity on the generating platform and a solver-derived tolerance elsewhere.
10. **T7.8's gate did not open a stored file.** The byte-identity test compared two in-process
    runs on a six-asset synthetic panel, so corrupted lines in `backtest_per_date.csv` would have
    left the suite green. It now compares against the stored bytes.
11. **T7.8's negative test did not run the gate.** It asserted only that its corrupted fixture
    differed from the stored bytes. The byte comparisons now go through one function, whose
    negative test asserts that it raises on a corrupted copy and passes the stored file.
12. **Four guards without a negative test.** Each could be broken with the suite green:
    `optimize.kkt_residuals` stubbed to return zeros (every T6.3 assertion rests on it);
    `regimes.partition_holds` replaced by `return True` (the gate on writing `regimes.csv`); the
    `raise` in `french.verify_archives` deleted (the provenance of every downstream number); R2b's
    `<=` flipped to `<`, changing the tail mask while the sidecar still states "ties by <=". Each
    is now negative-tested (T6.3, 9.9, T5.1).
13. **The engine's window assertions (T7.1).** The window checks T7.1 assigns to the engine lived
    only in a test that rebuilt the window itself; `run_backtest` contained no such assertions.
    `backtest.check_window` now asserts the window's length, its end before t and its contiguity on
    every rebalance, each failure mode negative-tested.
14. **A lookahead no test could see (T7.1).** A survivorship filter in `admissible()` looking at
    months after t would have passed the whole suite, since every fixture and the evaluated panel
    had no missing cells. A panel with holes after t is now in the fixtures.
15. **The centring checker (T7.3).** `tools/check_centring.py` missed the two-statement spelling
    `mu = X.mean(axis=0)` then `X = X - mu`, which, written into the engine, re-centred with every
    gate green and collapsed the uncentred variant onto the centred one. The checker now resolves
    names bound to a `.mean(...)` call.
16. **The ranking checker (T7.10).** `tools/check_no_ranking.py` inspected only ordering-method
    calls, so a bare inequality between two metrics, the case its own docstring names, passed. It
    now also flags an ordering comparison with a metric name on both sides.
17. **The uncentred table was gated (T7).** T7 lists the uncentred sensitivity table as REPORTED,
    but a test asserted `sd_ann_excess_diff < 0.01` on it. The assertion is removed, and only the
    table's row count is checked.
18. **T9.1's agreement bound.** Recorded as at most 8.9e-16 across four shapes, although the test
    was already parametrized over six. Re-measured after `lw_const_corr` was built on
    `const_corr_target`, which moved the rounding path, the bound is 6.66e-16, at n = p = 30.
19. **The regime counts over the full series (9.9).** The loss-regime counts 19 and 40, attributed
    to the full series, are those of the 1081 labelled months that `regimes.summary()` reports; the
    full series gives 34 and 60. The in-span counts of 10 and 22, and every conclusion drawn from
    them, are unaffected.
20. **The round-trip claim (9.7).** The policy credited `float_format="%.16e"` alone with an exact
    IEEE-754 round-trip, while pandas' default and `"high"` parsers are both lossy at the 17th
    significant digit. The policy is the pair, `%.16e` on write and `float_precision="round_trip"`
    on read.
21. **Universal claims that hold with a frequency.** Five statements in the code's documentation,
    two also in section 7, were stated as always true: identical columns give γ̂ = 0 exactly; at
    p = 2 the zero-dispersion guard misses; an empty active set gives ρ_constraint exactly 0.0;
    `residual_total == 1 − cos²θ`; sklearn also returns ρ̂ = 1 when the OAS denominator vanishes.
    Each now carries its measured frequency or its exception (section 7, 9.10).
22. **The headline ratio (9.14).** The headline was first "two to thirteen times" the shrinkage the
    estimators choose; neither bound was a statistic of the stored file, and the upper came from
    the off-target cell with a near-zero ρ_input. It is now 2.5x and 5.8x, for the two estimators
    whose own target is the identity, with off-target cells flagged.
23. **M3's cosine clause.** Comparing aim·√share_v with the stored cos θ cannot detect an error
    in `share_v`, since `aim` divides by √share_v and the factor cancels. `share_v` is checked by
    M3's projection clause, by M4 and by a second route through the projection coefficients.
24. **M6 checked determinism only.** M6 recomputed the tables through the script's own
    functions, so shifted industry labels in `mechanism_by_asset.csv`, counts or medians over the
    wrong months or assets, and summary columns formed on the wrong rows passed every gate and test.
    No stored number was wrong. Vintage-free tests now recompute every column by joining the
    stored inputs by industry name, with a negative control for shifted labels.
25. **Remainder against whole intensity (10.1).** The constraint's remainder, a median of 0.029 on
    the matched rows, was set beside the estimators' whole intensities, 0.068 and 0.031, which keep
    their own uniform part, and suggested that the constraint's implied shrinkage falls below
    theirs. Section 10.1 splits the estimators' own move the same way, and its reading rules require
    the estimator's own remainder beside the constraint's.
26. **Where settings and labels are recorded.** T6.7 placed the solver settings in the run's
    sidecar and named a `SOLVER_TOL`; T7 put the INFRASTRUCTURE label in every output file; R2b put
    c5 in a file header; scope decision 3 counted 48 industries from 1963-07. The settings are in
    `optimize.CLARABEL_OPTS` and `optimize.OSQP_OPTS`, the label in `backtest.sidecar.json`, c5 in
    `regimes.sidecar.json`, and 47 industries are complete from 1963-07. The criteria now say so.
