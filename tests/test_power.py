"""Unit tests for src/evaluation/power.py."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from src.evaluation.power import minimum_detectable_effect


def test_mde_matches_normal_approximation_formula():
    se = 0.05
    expected = (norm.ppf(1 - 0.05 / 2) + norm.ppf(0.80)) * se

    assert minimum_detectable_effect(se, alpha=0.05, power=0.80) == pytest.approx(expected)


def test_mde_increases_with_standard_error():
    small = minimum_detectable_effect(0.02)
    large = minimum_detectable_effect(0.10)

    assert large > small


def test_mde_increases_with_required_power():
    low_power = minimum_detectable_effect(0.05, power=0.60)
    high_power = minimum_detectable_effect(0.05, power=0.95)

    assert high_power > low_power


def test_mde_returns_nan_for_zero_or_nan_standard_error():
    assert np.isnan(minimum_detectable_effect(0.0))
    assert np.isnan(minimum_detectable_effect(float("nan")))
