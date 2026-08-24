"""Bootstrap confidence intervals for the delta-IC research metric."""

from __future__ import annotations

import numpy as np

from src.evaluation.metrics import information_coefficient


def bootstrap_delta_ic_ci(
    pred_baseline: np.ndarray,
    pred_augmented: np.ndarray,
    y_true: np.ndarray,
    n_iterations: int,
    seed: int,
    ci: float = 0.95,
) -> tuple[float, float, float]:
    """Bootstrap the delta-IC (augmented - baseline) confidence interval.

    Resamples event indices with replacement, applying the same resampled
    indices to all three arrays together so the baseline/augmented/true-return
    pairing per event is preserved. Returns
    `(point_estimate, lower_bound, upper_bound)`, where the point estimate is
    computed once on the full (non-resampled) sample and the bounds are the
    `(1-ci)/2` and `1-(1-ci)/2` percentiles of the bootstrap distribution.

    Deterministic for a fixed `seed`: two calls with identical inputs and
    seed produce identical output, since resampling uses
    `numpy.random.default_rng(seed)` rather than global numpy random state.
    """
    point_estimate = information_coefficient(pred_augmented, y_true) - information_coefficient(
        pred_baseline, y_true
    )

    rng = np.random.default_rng(seed)
    n_events = len(y_true)
    deltas = np.empty(n_iterations)
    for i in range(n_iterations):
        idx = rng.integers(0, n_events, size=n_events)
        ic_aug = information_coefficient(pred_augmented[idx], y_true[idx])
        ic_base = information_coefficient(pred_baseline[idx], y_true[idx])
        deltas[i] = ic_aug - ic_base

    lower_percentile = (1 - ci) / 2 * 100
    upper_percentile = (1 - (1 - ci) / 2) * 100
    lower_bound = float(np.percentile(deltas, lower_percentile))
    upper_bound = float(np.percentile(deltas, upper_percentile))
    return point_estimate, lower_bound, upper_bound
