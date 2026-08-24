"""Forward-return LABEL computation — deliberately separate from feature functions.

Unlike every other module in this package, these functions use price data that
occurs AFTER their reference date on purpose: they compute the prediction target,
not a feature, so look-ahead rules do not apply here. Keeping this in its own
module makes that distinction unambiguous to callers and reviewers.
"""

from __future__ import annotations

from datetime import date

import pandas as pd


def compute_forward_return(
    price_df: pd.DataFrame, event_date: date, horizon_trading_days: int
) -> float:
    """Return the pct change in close price from `event_date` to the close
    `horizon_trading_days` trading rows later.

    Returns NaN (rather than raising) when there isn't enough future price
    history to reach the horizon — expected near the end of the available data.
    """
    future = price_df.loc[price_df["date"] >= event_date].sort_values("date")
    if future.empty or future["date"].iloc[0] != event_date:
        return float("nan")
    if len(future) <= horizon_trading_days:
        return float("nan")

    start_close = future["close"].iloc[0]
    end_close = future["close"].iloc[horizon_trading_days]
    if start_close == 0:
        return float("nan")
    return (end_close - start_close) / start_close
