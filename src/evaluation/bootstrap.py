"""Bootstrap confidence intervals for the delta-IC research metric."""

from __future__ import annotations

import numpy as np

from src.evaluation.metrics import cross_sectional_information_coefficient


def _block_bootstrap_draw(
    group_to_indices: dict, unique_groups: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Draw one block-bootstrap resample: sample whole groups (e.g. quarters)
    with replacement, rather than individual events, so events that share a
    group's common time-window dependence are always resampled together.

    Returns (event_indices, block_labels) where block_labels re-numbers each
    drawn block 0..n_groups-1 by draw order — necessary because the same
    original group can be drawn more than once, and each draw must still be
    scored as its own cross-sectional group rather than silently merged back
    into one under the shared original label.
    """
    sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
    blocks = [group_to_indices[group] for group in sampled_groups]
    block_labels = np.concatenate(
        [np.full(len(block), block_id) for block_id, block in enumerate(blocks)]
    )
    return np.concatenate(blocks), block_labels


def bootstrap_delta_ic_ci(
    pred_baseline: np.ndarray,
    pred_augmented: np.ndarray,
    y_true: np.ndarray,
    group_labels: np.ndarray,
    n_iterations: int,
    seed: int,
    ci: float = 0.95,
) -> tuple[float, float, float, float]:
    """Block-bootstrap the delta cross-sectional-IC (augmented - baseline)
    confidence interval, resampling whole groups (e.g. quarters) rather than
    individual events.

    Events in the same group (calendar quarter) share a common time-window/
    macro shock and aren't independent draws; an i.i.d. event-level bootstrap
    would treat them as independent and understate the true CI width. This
    resamples `group_labels`' unique values with replacement each iteration
    (see `_block_bootstrap_draw`) and applies the same drawn indices to all
    three arrays together so the baseline/augmented/true-return pairing per
    event is preserved. Returns
    `(point_estimate, lower_bound, upper_bound, bootstrap_se)`, where the
    point estimate is computed once on the full (non-resampled) sample, the
    bounds are the `(1-ci)/2` and `1-(1-ci)/2` percentiles of the bootstrap
    distribution, and `bootstrap_se` is that distribution's standard
    deviation — reused by `src.evaluation.power.minimum_detectable_effect`
    rather than re-deriving a normal-approximation SE from the percentile
    bounds.

    Deterministic for a fixed `seed`: two calls with identical inputs and
    seed produce identical output, since resampling uses
    `numpy.random.default_rng(seed)` rather than global numpy random state.
    """
    point_estimate = cross_sectional_information_coefficient(
        pred_augmented, y_true, group_labels
    ) - cross_sectional_information_coefficient(pred_baseline, y_true, group_labels)

    unique_groups = np.unique(group_labels)
    group_to_indices = {group: np.flatnonzero(group_labels == group) for group in unique_groups}

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_iterations)
    for i in range(n_iterations):
        idx, block_labels = _block_bootstrap_draw(group_to_indices, unique_groups, rng)
        ic_aug = cross_sectional_information_coefficient(
            pred_augmented[idx], y_true[idx], block_labels
        )
        ic_base = cross_sectional_information_coefficient(
            pred_baseline[idx], y_true[idx], block_labels
        )
        deltas[i] = ic_aug - ic_base

    lower_percentile = (1 - ci) / 2 * 100
    upper_percentile = (1 - (1 - ci) / 2) * 100
    lower_bound = float(np.percentile(deltas, lower_percentile))
    upper_bound = float(np.percentile(deltas, upper_percentile))
    return point_estimate, lower_bound, upper_bound, float(np.std(deltas))
