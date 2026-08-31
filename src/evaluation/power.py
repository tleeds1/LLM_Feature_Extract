"""Minimum-detectable-effect (MDE) analysis for the bootstrap delta-IC test.

Turns a bare "not significant" result into an honest statement of what
effect size the test could and couldn't have detected — standard quant
research practice, since a null result with an underpowered sample is a
different finding from a null result with a well-powered one.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def minimum_detectable_effect(
    standard_error: float, alpha: float = 0.05, power: float = 0.80
) -> float:
    """Return the smallest |effect size| a two-sided test at significance
    `alpha` and statistical `power` could reliably detect, given the sampling
    distribution's `standard_error` (e.g. the std of the bootstrap delta-IC
    draws from `bootstrap_delta_ic_ci`).

    Uses the standard normal-approximation formula
    MDE = (z_{1-alpha/2} + z_{power}) * standard_error, valid when the
    sampling distribution is approximately normal — reasonable here since
    each bootstrap draw is itself an average of many quarter-block ICs.
    Returns NaN if `standard_error` is NaN or zero (undefined).
    """
    if np.isnan(standard_error) or standard_error == 0:
        return float("nan")
    z_alpha = norm.ppf(1 - alpha / 2)
    z_power = norm.ppf(power)
    return float((z_alpha + z_power) * standard_error)
