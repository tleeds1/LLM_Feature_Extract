"""Volume z-score, comparing the cutoff day's volume to its own trailing history."""

from __future__ import annotations

from datetime import date

import pandas as pd


def compute_volume_zscore(price_df: pd.DataFrame, as_of_date: date, window_days: int) -> float:
    """Return the z-score of volume on `as_of_date` relative to the mean/std of
    volume over the trailing `window_days` window ending at, but excluding,
    `as_of_date`.

    The cutoff day itself is excluded from the trailing window so the day being
    scored is compared against prior history, not against itself.

    Returns NaN when `as_of_date` is not present in `price_df` or when there is
    not enough trailing history to form `window_days` prior observations, or when
    the trailing window has zero variance (undefined z-score).
    """
    history = price_df.loc[price_df["date"] <= as_of_date].sort_values("date")
    if history.empty or history["date"].iloc[-1] != as_of_date:
        return float("nan")

    current_volume = history["volume"].iloc[-1]
    trailing_volume = history["volume"].iloc[:-1]
    if len(trailing_volume) < window_days:
        return float("nan")

    trailing_window = trailing_volume.iloc[-window_days:]
    window_std = trailing_window.std()
    if window_std == 0 or pd.isna(window_std):
        return float("nan")
    return (current_volume - trailing_window.mean()) / window_std
