"""Trailing price momentum, computed strictly from data available as of a cutoff date."""

from __future__ import annotations

from datetime import date

import pandas as pd


def compute_momentum(price_df: pd.DataFrame, as_of_date: date, window_days: int) -> float:
    """Return the pct change in close price from `window_days` trading rows before
    `as_of_date` to the close on `as_of_date`, using only rows with date <= as_of_date.

    Returns NaN (rather than raising) when there isn't enough trailing history —
    this is expected for events near the start of a ticker's price history, and
    callers decide downstream how to treat the missing value.
    """
    history = price_df.loc[price_df["date"] <= as_of_date].sort_values("date")
    if len(history) <= window_days:
        return float("nan")

    end_close = history["close"].iloc[-1]
    start_close = history["close"].iloc[-1 - window_days]
    if start_close == 0:
        return float("nan")
    return (end_close - start_close) / start_close
