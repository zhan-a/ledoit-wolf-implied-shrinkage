# The algebra of the implied-shrinkage measurement

Two derivations that are the repository's own: the projection of the constraint-implied covariance
onto a shrinkage line (section 2; TARGETS.md T8.5) and the split of its coefficient by asset
(section 3; TARGETS.md section 10).

## 1. Notation

Matrices are p × p and symmetric, 1 is the vector of ones, and X is the n × p window of one
rebalance, observations in rows.

- **Inner product:** ⟨A, B⟩ = tr(ABᵗ)/p and ‖A‖² = ⟨A, A⟩ (Ledoit and Wolf 2004a, Section 2.1,
  p. 368; Definition 1, p. 376).
- **Sample covariance:** S = XᵗX/n (2004a, Section 2, p. 367, and Section 3.2, p. 377), and
  m = tr(S)/p.
- **Target T:** the scaled identity mI (2004a, eq (14), p. 380), or the constant-correlation target
  F (Ledoit and Wolf 2004b, Appendix A, eq 3):

      r̄ = (2/((p−1)p)) · Σ_{i<j} s_ij/√(s_ii s_jj),   f_ii = s_ii,   f_ij = r̄·√(s_ii s_jj) for i ≠ j

- **Estimator's matrix Σ̂:** S itself; S* (2004a, eq (14)) or Oracle Approximating Shrinkage (Chen
  et al. 2010, eq (23)), which shrink toward mI; or the constant-correlation estimator (2004b,
  Appendix B), which shrinks toward F.
- **Implied covariance:** Σ̃ = Σ̂ − (λ1ᵗ + 1λᵗ), where the long-only minimum-variance weights ω on
  Σ̂ satisfy Σ̂ω = ν1 + λ, with ν the multiplier of 1ᵗω = 1 and λ those of ω ≥ 0 (Jagannathan and Ma
  2003, Proposition 1, p. 1655). The portfolios are uncapped; a weight cap adds terms (Jagannathan,
  Ma and Zhang 2019, eq (10); TARGETS.md T8.4).
- **Uniform shifts:** for fully invested ω, ωᵗ(A + c·11ᵗ)ω = ωᵗAω + c, so adding c·11ᵗ leaves
  every minimum-variance portfolio unchanged, and optimiser outputs are blind to it.

## 2. Resolving Σ̃ onto the shrinkage line

Derived here; pre-registered as TARGETS.md T8.5. The shrinkage direction is D = T − S,
anchored at S on every row. The 1/p of the inner product cancels in every ratio below.

**The three intensities** are the coefficients of the orthogonal projections onto D:

    ρ_input       = ⟨Σ̂ − S,  D⟩ / ‖D‖²          what the estimator did
    ρ_constraint  = ⟨Σ̃ − Σ̂, D⟩ / ‖D‖²          what the constraint added
    ρ_total       = ⟨Σ̃ − S,  D⟩ / ‖D‖²          the two together

`ρ_total = ρ_input + ρ_constraint` by linearity, gated to 1e-12. On the sample-covariance row
Σ̂ = S, so ρ_input = 0 and ρ_constraint = ρ_total.

**Fit of the line.**

    residual_total = ‖Σ̃ − S − ρ_total·D‖² / ‖Σ̃ − S‖²
    residual_input = ‖Σ̂ − S − ρ_input·D‖² / ‖Σ̂ − S‖²
    cos θ          = ⟨Σ̃ − S, D⟩ / (‖Σ̃ − S‖·‖D‖)

with `residual_total = 1 − cos²θ`. A ρ near 1 with a residual near 1 is far from the line, so a
coefficient is quoted with its residual.

**Closed form.** Since Σ̃ − Σ̂ = −(λ1ᵗ + 1λᵗ) and D is symmetric, tr(λ1ᵗD) = tr(1λᵗD) = 1ᵗDλ and

    ⟨Σ̃ − Σ̂, D⟩ = −tr((λ1ᵗ + 1λᵗ)D)/p = −2·(1ᵗDλ)/p

    ρ_constraint = 2·1ᵗ(S − T)λ / (p·‖D‖²)

so ρ_constraint depends only on λ and the vector (S − T)1. The projection and the closed form are
gated to agree at 1e-12 relative (`tests/test_implied.py`, T8.3).

**Uniform shifts.** Adding c·11ᵗ to Σ̃ leaves every minimum-variance portfolio unchanged
(section 1) and moves the coefficient, since ⟨c·11ᵗ, D⟩ = c·1ᵗD1/p is generally non-zero. T8.3 gates
that such a perturbation moves ρ_constraint.

**Degenerate cases,** fixed before any run. ‖D‖² = 0 (the target equals S) is reported as null. An
empty active set has λ = 0, so ρ_constraint = 0. Values outside [0, 1] are reported as they are,
with their frequency.

## 3. The constraint's coefficient, asset by asset

Derived here; pre-registered with TARGETS.md section 10, except the last part. Let

    g = (S − T)1,   gᵢ = Σⱼ (S − T)ᵢⱼ

be the row sums of S − T, so that D1 = −g.

**Contributions.** The closed form of section 2 is a sum over assets:

    ρ_constraint = 2·λᵗg / (p·‖D‖²) = Σᵢ cᵢ,   cᵢ = 2·λᵢ·gᵢ / (p·‖D‖²)

Held assets have λᵢ = 0 up to solver residue, so the active set carries the coefficient, and each
contribution has the sign of its row sum:

- identity, T = mI: gᵢ = Σⱼ Sᵢⱼ − m, which is p times asset i's covariance under S with the equally
  weighted portfolio, less the average variance;
- constant correlation, T = F: gᵢ = Σ_{j≠i} √(s_ii s_jj)·(R_ij − r̄), with R_ij the sample
  correlation: asset i's correlations in excess of the average, weighted by volatility.

**The uniform part and the rest.** With λ̄ = 1ᵗλ/p and ḡ = 1ᵗg/p,

    −(λ1ᵗ + 1λᵗ) = −2λ̄·11ᵗ − (λ°1ᵗ + 1λ°ᵗ),   λ° = λ − λ̄1

The two parts are orthogonal, ⟨11ᵗ, λ°1ᵗ + 1λ°ᵗ⟩ = 2·1ᵗλ° = 0, so the first is the projection of
the move onto 11ᵗ: a uniform shift, which leaves every fully invested minimum-variance portfolio
unchanged (section 1). Since λᵗg = p·λ̄·ḡ + Σᵢ(λᵢ − λ̄)(gᵢ − ḡ),

    ρ_level = 2·λ̄·ḡ / ‖D‖²
    ρ_shape = 2·Σᵢ (λᵢ − λ̄)(gᵢ − ḡ) / (p·‖D‖²)
    ρ_constraint = ρ_level + ρ_shape

ρ_shape is twice the across-asset covariance of the multipliers with the row sums, divisor p, over
‖D‖². Every Σ̃ + c·11ᵗ passes T8.1's self-oracle, because (Σ̃ + c·11ᵗ)ω = (ν + c)1 for the long-only
ω, and adding c·11ᵗ replaces λ by λ − (c/2)1, which moves λ̄ and leaves λ° alone. So ρ_level depends
on which member of that family Jagannathan and Ma's formula picks, and ρ_shape does not. The member
nearest Σ̂ is c = 2λ̄, and its coefficient is ρ_shape.

**Reach and aim.** Every move −(λ1ᵗ + 1λᵗ) lies in the p-dimensional subspace
V = {a1ᵗ + 1aᵗ : a ∈ ℝᵖ}. The normal equations p·aₖ + 1ᵗa = (D1)ₖ give the orthogonal projection of
D onto V as P(D) = a1ᵗ + 1aᵗ with

    aₖ = [ (D1)ₖ − 1ᵗD1/(2p) ] / p

and, with D1 = −g,

    share_V = ‖P(D)‖² / ‖D‖² = 2·( gᵗg − (1ᵗg)²/(2p) ) / (p²·‖D‖²)

which is 1 when D ∈ V and 1/p when D = I. The move Δ = −(λ1ᵗ + 1λᵗ) lies in V, so
⟨Δ, D⟩ = ⟨Δ, P(D)⟩ and

    cos(Δ, D) = aim·√share_V,   aim = cos(Δ, P(D))

hence cos²(Δ, D) ≤ share_V for every λ. share_V belongs to the window and the target, aim to the
multipliers. With ⟨Δ, D⟩ = 2λᵗg/p and ‖Δ‖² = 2·λᵗλ + 2(1ᵗλ)²/p,

    aim = (2λᵗg/p) / ( ‖Δ‖·√(share_V·‖D‖²) )

On the sample-covariance row Δ = Σ̃ − S, and cos(Δ, D) is the cos θ of section 2.

**Concentration and cancellation,** over the active set A:

    concordance = |Σ_{i∈A} cᵢ| / Σ_{i∈A} |cᵢ|
    n_effective = (Σ_{i∈A} |cᵢ|)² / Σ_{i∈A} cᵢ²

concordance is 1 when every active contribution has one sign and falls toward 0 as they cancel;
n_effective is the number of equal contributions with the same concentration.

**The uniform share of the line itself.** Specified after the tables of TARGETS.md section 10 had
been computed (section 10.1 gives the reason). The share of ‖D‖² along
11ᵗ is

    u = ⟨D, 11ᵗ⟩² / (‖11ᵗ‖²·‖D‖²) = (1ᵗg)² / (p³·‖D‖²) = ḡ² / (p·‖D‖²)

since ⟨D, 11ᵗ⟩ = 1ᵗD1/p = −ḡ and ‖11ᵗ‖² = p. It is 1 when D is a multiple of 11ᵗ, 1/p when D = I,
and u ≤ share_V because 11ᵗ lies in V.

An estimator that shrinks toward T has Σ̂ = S + ρ_input·D, so its own move splits the same way:

    ρ_input = ρ_input·u + ρ_input·(1 − u)

ρ_input·u is the coefficient of its uniform part, the projection −ρ_input·(ḡ/p)·11ᵗ, and
ρ_input·(1 − u) that of its remainder: the counterparts of ρ_level and ρ_shape. On a row where the
estimator's own target is T, the constraint is compared with the estimator in two ways,

    ratio_whole = ρ_constraint / ρ_input
    ratio_shape = ρ_shape / (ρ_input·(1 − u))

with ratio_shape/ratio_whole = (1 − ρ_level/ρ_constraint) / (1 − u). ratio_shape is the smaller
where the constraint's move is more uniform than the line, ρ_level/ρ_constraint > u. Dividing
ρ_shape by ρ_input would mix a remainder with a whole. Both remainders keep the other freedom of
minimum-variance weights, a positive multiple of the matrix.

## References

Chen, Wiesel, Eldar and Hero (2010). Shrinkage algorithms for MMSE covariance estimation. *IEEE
Transactions on Signal Processing* 58(10), 5016-5029.

Jagannathan and Ma (2003). Risk reduction in large portfolios: why imposing the wrong constraints
helps. *Journal of Finance* 58(4), 1651-1683.

Jagannathan, Ma and Zhang (2019). A note on "Risk reduction in large portfolios: why imposing the
wrong constraints helps". *Journal of Finance* 74(5), 2689-2696.

Ledoit and Wolf (2004a). A well-conditioned estimator for large-dimensional covariance matrices.
*Journal of Multivariate Analysis* 88(2), 365-411.

Ledoit and Wolf (2004b). Honey, I shrunk the sample covariance matrix. *Journal of Portfolio
Management* 30(4), 110-119.
