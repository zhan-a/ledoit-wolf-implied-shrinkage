# A reproduction hazard in the Ledoit-Wolf (2004) simulation design

Every number below is read from `data/derived/central_design.csv` (written by
`experiments/run_central_design.py`), from `data/derived/fixed_sigma_check.csv` (written by
`experiments/run_figure9.py`) or from a test in the repository, named where it is quoted.

## The ambiguity

The Monte Carlo of Ledoit and Wolf (2004, §4.2, p. 384) draws the eigenvalues of the population
covariance Σ "according to a log-normal distribution", sets their grand mean μ to one, and sets
"the cross-sectional dispersion of population eigenvalues" α² to 1/2 at the central design. That
sentence admits two constructions:

- **(P)** α² is a parameter of the drawing distribution: the log-normal is chosen so that the
  population variance of an eigenvalue is α², with E[λ] = 1, and p eigenvalues are drawn.
- **(R)** α² is a property of the matrix drawn: the realized dispersion ‖Σ − μI‖² of the p
  eigenvalues obtained is held at exactly α² in every replication, and the realized grand mean at
  exactly 1.

The paper decides it on p. 368 (§2.1), where α² is defined as α² = ‖Σ − μI‖², with μ = ⟨Σ, I⟩ and
‖A‖² = tr(AAᵗ)/p: a deterministic functional of the realized Σ. Reading (R) is the paper's. Reading
(P) is what this repository implemented first, as the working default of TARGETS.md ambiguity A1.

## What each reading produces

Central design, p = 20, n = 40, α² = 1/2.

| | risk of S | risk of S* | PRIAL |
|---|---|---|---|
| paper, Table 2 (p. 385), 1,000 replications | 0.5372 (0.0033) | 0.2723 (0.0013) | 49.3% |
| reading (R), 100,000 replications, seed 4242 | 0.5371 (0.0003) | 0.2710 (0.0001) | 49.54% (0.03) |
| reading (P), 100,000 replications, seed 4242 | 0.5494 (0.0007) | 0.2530 (0.0004) | 53.95% (0.05) |
| reading (R), 1,000 replications, seed 20040 | 0.5424 (0.0035) | 0.2700 (0.0012) | 50.22% (0.33) |
| reading (P), 1,000 replications, seed 20040 | 0.5578 (0.0069) | 0.2511 (0.0044) | 54.99% (0.54) |

Source: `data/derived/central_design.csv`, columns `risk_s`, `se_s`, `risk_star`, `se_star`,
`prial`, `se_prial`; reading (R) is `convention = realized`, reading (P) is
`convention = population`. Parentheses are Monte-Carlo standard errors.

Under reading (R) the risk of S sits 0.03 of the paper's own standard error from the printed
value and the risk of S* 0.98 of it. Under reading (P) the PRIAL is 4.4 percentage points higher
at 100,000 replications and 4.8 points higher at 1,000: the offset persists with more
replications, so it belongs to the design point simulated.

The closed form shows why. For Gaussian data with known zero mean the risk of the sample
covariance is E‖S − Σ‖² = [(tr Σ)² + tr(Σ²)]/(pn) = (pμ² + μ² + α²)/n, a function of Σ only
through μ and α² (Ledoit and Wolf 2004, §2.1, p. 368; the test suite checks the harness against
this form to 2% at 20,000 draws). A simulation in which the realized μ and α² vary from draw to
draw runs at a random point around the design it reports.

## Why the usual checks did not catch it

Reading (P) passed every check the repository had before the simulation gate existed:

1. **The estimator oracle.** `lw_identity` agrees with `sklearn.covariance.LedoitWolf` to
   `rtol 1e-8` on the matrix and `1e-10` on the intensity, over six shapes
   (`tests/test_estimators.py`). The oracle checks the estimator on whatever data it is given.
2. **The moment test on the drawn eigenvalues.** Under (P) the drawn spectrum has population mean 1
   and population variance α², as the specification then demanded, so the test of that
   specification passes (`test_draw_covariance_matches_its_pinned_moments`). The defect was in the
   specification, which the test takes as given.
3. **The closed-form risk check.** E‖S − Σ‖² reproduces [(tr Σ)² + tr(Σ²)]/(pn) under both
   readings, because the identity is conditional on Σ
   (`test_replication_risk_matches_closed_form_beta_squared`).
4. **Plausibility.** A PRIAL near 54% is positive, below 100, and rises with p·n.

Mutation testing has the same limit: it probes the implementation, and the defect was in the
choice of what to implement.

What caught it was the test of TARGETS.md T4's analytic anchor
(`test_simulated_prial_converges_to_analytic_curve`): at p = 20, n = 40, the simulated PRIAL must
lie within three Monte-Carlo standard errors of the analytic asymptote
(p/n)/(p/n + α²) = 50%. Under (P) it missed by 9.2 standard errors at 1,000 replications (54.99
against 50, standard error 0.54). Two properties of the test mattered. It named a value: a gate phrased as "shrinkage should help" passes at 54.99%. And
it was tight: a tolerance of ten percentage points passes too. Had either been looser, reading (P)
would have propagated into every figure and table, internally consistent, reproducible from
the repository's code, and wrong in a way no downstream check could detect.

## The construction used, and a trap inside it

Reading (R) holds two realized moments exact in every replication: (1/p)Σλᵢ = 1 and
(1/p)Σ(λᵢ − 1)² = α². With λᵢ = exp(m + s zᵢ) and z a centred standard-normal draw, the
constraints reduce to e^m = 1/G₁(s) and G₂(s)/G₁(s)² = 1 + α², where
G_k(s) = (1/p)Σᵢ exp(k s zᵢ); s is found by a bracketing root solve. Every eigenvalue is positive
by construction, and a test in the repository asserts that the two realized moments hold to
`1e-12` and `1e-10` relative (`test_draw_covariance_carries_the_papers_alpha_squared_exactly`).

The obvious alternative, shifting and scaling log-normal draws affinely to hit both moments, is
invalid: it can drive eigenvalues negative. An early implementation of it reproduced Table 2 all
the same.

**Branch (i) stays open.** Whether Σ is redrawn every replication or fixed per design point is a
separate question, at first taken as settled by reading (R). Table 2 is the same under both,
because the risk of S depends on Σ only through μ and α²:
five fixed Σ with condition numbers from 9.1 to 18.0 give PRIAL between 48.49% and 49.68%,
against 49.58% for Σ redrawn each time (`data/derived/fixed_sigma_check.csv`, columns
`kappa_sigma`, `prial`, 20,000 replications each). Figure 9 can distinguish them, and at small p
the redrawn construction fails three of the nine claims of TARGETS.md T3, because forcing the
realized dispersion to exactly α² with four or five eigenvalues sometimes requires an eigenvalue
near zero (TARGETS.md ambiguity A1).

## What the finding establishes

- Reading (P) is inconsistent with the paper's §2.1 definition of α²; at the central design it
  raises PRIAL by 4.4 percentage points; and it passes the estimator oracle, the moment test and
  the closed-form risk identity. A gate fixed in advance with a named value and a tight tolerance
  catches it.
- The paper states the definition on p. 368, and its own numbers are consistent with it.
- The agreement concerns the central design, the only tabulated simulation result in the paper;
  every other comparison is against a plotted curve read by eye.

## Reproducing

```
# both readings, both replication counts, written to data/derived/
python experiments/run_central_design.py
# both readings under test
pytest tests/test_simulation.py -q
```

Reading (P) remains available as `draw_covariance(..., convention="population")` and is asserted
to inflate PRIAL above 52% and by more than five standard errors in
`test_population_variance_convention_inflates_prial`.

## Reference

Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance
matrices. *Journal of Multivariate Analysis* 88(2), 365-411. Definitions §2.1 p. 368; simulation
design §4.2 p. 384; Table 2 p. 385; Figure 8 p. 387.
