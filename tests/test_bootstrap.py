"""Unit tests for src/evaluation/bootstrap.py."""

from __future__ import annotations

import numpy as np

from src.evaluation.bootstrap import _block_bootstrap_draw, bootstrap_delta_ic_ci


def _synthetic_arrays(n_events: int = 100, seed: int = 0):
    rng = np.random.default_rng(seed)
    y_true = rng.normal(size=n_events)
    pred_baseline = rng.normal(size=n_events)
    pred_augmented = y_true + rng.normal(scale=0.5, size=n_events)
    # 10 groups of 10 events each, standing in for calendar quarters.
    group_labels = np.repeat(np.arange(10), 10)
    return pred_baseline, pred_augmented, y_true, group_labels


def test_point_estimate_within_ci_bounds():
    pred_baseline, pred_augmented, y_true, group_labels = _synthetic_arrays()
    point, lower, upper, se = bootstrap_delta_ic_ci(
        pred_baseline, pred_augmented, y_true, group_labels, n_iterations=1000, seed=42
    )
    assert lower <= point <= upper
    assert se >= 0


def test_same_seed_is_reproducible():
    pred_baseline, pred_augmented, y_true, group_labels = _synthetic_arrays()
    result_a = bootstrap_delta_ic_ci(
        pred_baseline, pred_augmented, y_true, group_labels, n_iterations=500, seed=7
    )
    result_b = bootstrap_delta_ic_ci(
        pred_baseline, pred_augmented, y_true, group_labels, n_iterations=500, seed=7
    )
    assert result_a == result_b


def test_different_seed_can_shift_ci():
    pred_baseline, pred_augmented, y_true, group_labels = _synthetic_arrays()
    result_a = bootstrap_delta_ic_ci(
        pred_baseline, pred_augmented, y_true, group_labels, n_iterations=500, seed=1
    )
    result_b = bootstrap_delta_ic_ci(
        pred_baseline, pred_augmented, y_true, group_labels, n_iterations=500, seed=2
    )
    assert result_a[0] == result_b[0]
    assert (result_a[1], result_a[2]) != (result_b[1], result_b[2])


def test_block_bootstrap_draw_keeps_each_groups_events_together():
    # Regression test for the switch from i.i.d. event resampling to block
    # resampling: a drawn block's indices must always come entirely from one
    # original group, never a mix of two groups' events.
    group_to_indices = {"Q1": np.array([0, 1]), "Q2": np.array([2, 3, 4])}
    unique_groups = np.array(["Q1", "Q2"])
    rng = np.random.default_rng(0)

    idx, block_labels = _block_bootstrap_draw(group_to_indices, unique_groups, rng)

    assert len(idx) == len(block_labels)
    for block_id in np.unique(block_labels):
        block_indices = set(idx[block_labels == block_id].tolist())
        assert block_indices in ({0, 1}, {2, 3, 4})
