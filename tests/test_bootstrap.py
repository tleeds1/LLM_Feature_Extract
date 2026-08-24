"""Unit tests for src/evaluation/bootstrap.py."""

from __future__ import annotations

import numpy as np

from src.evaluation.bootstrap import bootstrap_delta_ic_ci


def _synthetic_arrays(n_events: int = 100, seed: int = 0):
    rng = np.random.default_rng(seed)
    y_true = rng.normal(size=n_events)
    pred_baseline = rng.normal(size=n_events)
    pred_augmented = y_true + rng.normal(scale=0.5, size=n_events)
    return pred_baseline, pred_augmented, y_true


def test_point_estimate_within_ci_bounds():
    pred_baseline, pred_augmented, y_true = _synthetic_arrays()
    point, lower, upper = bootstrap_delta_ic_ci(
        pred_baseline, pred_augmented, y_true, n_iterations=1000, seed=42
    )
    assert lower <= point <= upper


def test_same_seed_is_reproducible():
    pred_baseline, pred_augmented, y_true = _synthetic_arrays()
    result_a = bootstrap_delta_ic_ci(
        pred_baseline, pred_augmented, y_true, n_iterations=500, seed=7
    )
    result_b = bootstrap_delta_ic_ci(
        pred_baseline, pred_augmented, y_true, n_iterations=500, seed=7
    )
    assert result_a == result_b


def test_different_seed_can_shift_ci():
    pred_baseline, pred_augmented, y_true = _synthetic_arrays()
    result_a = bootstrap_delta_ic_ci(
        pred_baseline, pred_augmented, y_true, n_iterations=500, seed=1
    )
    result_b = bootstrap_delta_ic_ci(
        pred_baseline, pred_augmented, y_true, n_iterations=500, seed=2
    )
    assert result_a[0] == result_b[0]
    assert (result_a[1], result_a[2]) != (result_b[1], result_b[2])
