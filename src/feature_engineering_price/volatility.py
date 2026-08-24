"""Trailing realized volatility, computed strictly from data available as of a cutoff date."""

from __future__ import annotations

from datetime import date

import pandas as pd


def compute_realized_volatility(
    price_df: pd.DataFrame, as_of_date: date, window_days: int
) -> float:
    """Return the standard deviation of daily simple returns over the trailing
    `window_days` window ending at `as_of_date` (rows with date <= as_of_date only).

    This is raw, non-annualized daily-return volatility — callers who need an
    annualized figure must scale it themselves (e.g. by sqrt(252)).

    Returns NaN when there isn't enough trailing history to form `window_days`
    return observations, rather than raising.
    """
    history = price_df.loc[price_df["date"] <= as_of_date].sort_values("date")
    if len(history) <= window_days:
        return float("nan")

    returns = history["close"].pct_change().dropna()
    trailing_returns = returns.iloc[-window_days:]
    return float(trailing_returns.std())
