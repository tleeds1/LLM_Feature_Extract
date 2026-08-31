"""Core evaluation metrics for comparing baseline vs. LLM-augmented models.

All functions are pure — they take arrays/scores in and return a float, with
no file I/O or knowledge of where the data came from. Degenerate statistical
inputs (zero variance, single class, too few events) return NaN rather than
raising, since these are expected occurrences on small quant-research samples
and callers need to keep aggregating results across many folds/tickers
without a crash halting the whole evaluation run.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def information_coefficient(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Spearman rank correlation between predicted score and true forward return.

    Returns NaN if either array has zero variance, since rank correlation is
    undefined when there is nothing to rank against (e.g. every event fell in
    the same fold and got an identical constant prediction).
    """
    if np.std(y_pred) == 0 or np.std(y_true) == 0:
        return float("nan")
    correlation, _ = spearmanr(y_pred, y_true)
    return float(correlation)


def cross_sectional_information_coefficient(
    y_pred: np.ndarray, y_true: np.ndarray, group_labels: np.ndarray
) -> float:
    """Mean of per-group (e.g. per calendar quarter) Spearman IC, rather than
    one IC pooled across all events.

    Events sharing a group (the same earnings-announcement quarter) also
    share a common market/macro window and aren't independent draws;
    pooling them into a single rank correlation overstates the effective
    sample size and ignores that dependence. Averaging IC within each group
    first is the standard cross-sectional approach. Groups too small or
    degenerate for a defined IC (see `information_coefficient`) are skipped
    rather than counted as 0. Returns NaN if no group produced a finite IC.
    """
    group_ics = [
        information_coefficient(y_pred[group_labels == label], y_true[group_labels == label])
        for label in np.unique(group_labels)
    ]
    finite_ics = [ic for ic in group_ics if not np.isnan(ic)]
    if not finite_ics:
        return float("nan")
    return float(np.mean(finite_ics))


def compute_auc(y_pred_proba: np.ndarray, y_true_binary: np.ndarray) -> float:
    """ROC-AUC of predicted up/down probability against the realized direction.

    Returns NaN if `y_true_binary` contains only one class, since AUC is
    undefined without both positive and negative examples to rank against
    each other.
    """
    if len(np.unique(y_true_binary)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true_binary, y_pred_proba))


def long_short_quintile_sharpe(
    y_pred_score: np.ndarray, fwd_return: np.ndarray, quintile: float, cost_bps: float = 0.0
) -> float:
    """Sharpe ratio of a long-short portfolio built from the extreme quintiles.

    Events are ranked by `y_pred_score`. The top `quintile` fraction is
    treated as a long position (payoff = +fwd_return) and the bottom
    `quintile` fraction as a short position (payoff = -fwd_return); all other
    events are excluded from the payoff series. `cost_bps` (basis points of
    notional) is subtracted from every position's payoff regardless of
    direction, modeling one round-trip (entry + exit) transaction cost per
    position; the default of 0 reproduces the frictionless backtest. Sharpe =
    mean / std of that per-event net payoff series.

    Deliberately NOT annualized: events are earnings-driven and irregularly
    spaced in calendar time, so there is no single trading-days-per-year
    factor that would make an annualized number meaningful here.

    Returns NaN if fewer than 2 events land in either side (std needs >=2
    points) or if the resulting payoff series has zero variance.
    """
    n_events = len(y_pred_score)
    n_side = int(n_events * quintile)
    if n_side < 2:
        return float("nan")

    order = np.argsort(y_pred_score)
    short_idx = order[:n_side]
    long_idx = order[-n_side:]

    gross_payoff = np.concatenate([fwd_return[long_idx], -fwd_return[short_idx]])
    payoff = gross_payoff - cost_bps / 10_000
    if np.std(payoff) == 0:
        return float("nan")
    return float(np.mean(payoff) / np.std(payoff))


def delta_ic(ic_augmented: float, ic_baseline: float) -> float:
    """Delta IC (augmented - baseline): the headline metric answering whether
    adding LLM-derived features improves rank correlation with forward returns.
    """
    return ic_augmented - ic_baseline
