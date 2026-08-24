"""Robustness filtering for re-running evaluation with outlier events excluded."""

from __future__ import annotations

import pandas as pd


def exclude_outlier_events(df: pd.DataFrame, return_col: str, std_threshold: float) -> pd.DataFrame:
    """Return `df` with rows whose `return_col` is more than `std_threshold`
    standard deviations from the column mean removed.

    Filtering only — callers re-run `metrics.py` functions on the result
    themselves, so this stays a single-purpose function usable for any
    robustness check without duplicating metric logic.
    """
    returns = df[return_col]
    deviation = (returns - returns.mean()).abs()
    within_threshold = deviation <= std_threshold * returns.std()
    return df.loc[within_threshold]
