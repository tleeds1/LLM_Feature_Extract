"""Unit tests for src/evaluation/metrics.py."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import (
    compute_auc,
    delta_ic,
    information_coefficient,
    long_short_quintile_sharpe,
)


def test_information_coefficient_perfect_positive_monotonic():
    y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_true = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    assert information_coefficient(y_pred, y_true) == pytest.approx(1.0)


def test_information_coefficient_perfect_inverse_monotonic():
    y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_true = np.array([50.0, 40.0, 30.0, 20.0, 10.0])
    assert information_coefficient(y_pred, y_true) == pytest.approx(-1.0)


def test_information_coefficient_zero_variance_returns_nan():
    y_pred = np.array([1.0, 1.0, 1.0, 1.0])
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    assert np.isnan(information_coefficient(y_pred, y_true))


def test_compute_auc_perfectly_separable():
    y_pred_proba = np.array([0.1, 0.2, 0.8, 0.9])
    y_true_binary = np.array([0, 0, 1, 1])
    assert compute_auc(y_pred_proba, y_true_binary) == pytest.approx(1.0)


def test_compute_auc_single_class_returns_nan():
    y_pred_proba = np.array([0.1, 0.2, 0.8, 0.9])
    y_true_binary = np.array([1, 1, 1, 1])
    assert np.isnan(compute_auc(y_pred_proba, y_true_binary))


def test_long_short_quintile_sharpe_perfect_ranking():
    n_events = 20
    y_pred_score = np.arange(n_events, dtype=float)
    # Monotonic in score, so predicted rank order exactly matches true return
    # order, but returns still vary within each quintile (avoids a
    # degenerate zero-variance payoff, which is a separate NaN case below).
    fwd_return = (y_pred_score - (n_events - 1) / 2) / n_events
    sharpe = long_short_quintile_sharpe(y_pred_score, fwd_return, quintile=0.2)
    assert np.isfinite(sharpe)
    assert sharpe > 1.0


def test_long_short_quintile_sharpe_too_few_events_returns_nan():
    y_pred_score = np.array([1.0, 2.0, 3.0])
    fwd_return = np.array([0.1, 0.2, 0.3])
    sharpe = long_short_quintile_sharpe(y_pred_score, fwd_return, quintile=0.2)
    assert np.isnan(sharpe)


def test_delta_ic_is_plain_subtraction():
    assert delta_ic(0.35, 0.20) == pytest.approx(0.15)
