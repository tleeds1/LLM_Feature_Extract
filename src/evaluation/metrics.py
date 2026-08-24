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
    y_pred_score: np.ndarray, fwd_return: np.ndarray, quintile: float
) -> float:
    """Sharpe ratio of a long-short portfolio built from the extreme quintiles.

    Events are ranked by `y_pred_score`. The top `quintile` fraction is
    treated as a long position (payoff = +fwd_return) and the bottom
    `quintile` fraction as a short position (payoff = -fwd_return); all other
    events are excluded from the payoff series. Sharpe = mean / std of that
    per-event payoff series.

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

    payoff = np.concatenate([fwd_return[long_idx], -fwd_return[short_idx]])
    if np.std(payoff) == 0:
        return float("nan")
    return float(np.mean(payoff) / np.std(payoff))


def delta_ic(ic_augmented: float, ic_baseline: float) -> float:
    """Delta IC (augmented - baseline): the headline metric answering whether
    adding LLM-derived features improves rank correlation with forward returns.
    """
    return ic_augmented - ic_baseline
