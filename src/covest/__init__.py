"""LW-2004 reproduction + JM constraint-implied-shrinkage extension.

Formulas cite their sources: Ledoit & Wolf (2004), JMVA 88(2), 365-411, for the reproduction,
report/algebra.md for the extension's algebra; every reproduction claim traces to TARGETS.md.
"""

from covest.estimators import lw_identity, lw_scalars, sample_cov
from covest.simulation import (
    analytic_prial,
    condition_number,
    draw_covariance,
    inner,
    loss,
    norm_sq,
    prial,
    replicate,
    replicate_conditioning,
    run_replications,
    simulate_condition_grid,
    simulate_grid,
)

__all__ = [
    "sample_cov",
    "lw_scalars",
    "lw_identity",
    "analytic_prial",
    "inner",
    "loss",
    "norm_sq",
    "prial",
    "draw_covariance",
    "replicate",
    "run_replications",
    "simulate_grid",
    "condition_number",
    "replicate_conditioning",
    "simulate_condition_grid",
]
