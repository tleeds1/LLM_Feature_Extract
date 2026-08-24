"""Orchestrates a single ticker-quarter event's price features + labels into the
output row contract consumed by the model training module. Pure in-memory
computation only — no file I/O lives in this package.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from src.feature_engineering_price.eps_surprise import compute_eps_surprise
from src.feature_engineering_price.labels import compute_forward_return
from src.feature_engineering_price.momentum import compute_momentum
from src.feature_engineering_price.volatility import compute_realized_volatility
from src.feature_engineering_price.volume_zscore import compute_volume_zscore
from src.utils.config import FeaturesPriceConfig


def _last_trading_date_before(price_df: pd.DataFrame, announcement_date: date) -> date | None:
    """Return the latest date in price_df strictly before announcement_date, the
    feature cutoff that guarantees no look-ahead. None if no such date exists
    (e.g. announcement predates the available price history).
    """
    prior_dates = price_df.loc[price_df["date"] < announcement_date, "date"]
    if prior_dates.empty:
        return None
    return prior_dates.max()


def _compute_asof_dependent_features(
    price_df: pd.DataFrame, as_of_date: date | None, cfg: FeaturesPriceConfig
) -> dict:
    momentum_features = {w: float("nan") for w in cfg.momentum_windows_days}
    realized_vol = float("nan")
    volume_zscore = float("nan")

    if as_of_date is not None:
        momentum_features = {
            w: compute_momentum(price_df, as_of_date, w) for w in cfg.momentum_windows_days
        }
        realized_vol = compute_realized_volatility(price_df, as_of_date, cfg.volatility_window_days)
        volume_zscore = compute_volume_zscore(price_df, as_of_date, cfg.volume_zscore_window_days)

    return {
        **{f"momentum_{w}d": v for w, v in momentum_features.items()},
        "realized_vol_20d": realized_vol,
        "volume_zscore": volume_zscore,
    }


def _compute_forward_return_features(
    price_df: pd.DataFrame, event_date: date, horizons: list[int]
) -> dict:
    return {f"fwd_return_{h}d": compute_forward_return(price_df, event_date, h) for h in horizons}


def baseline_feature_columns(cfg: FeaturesPriceConfig) -> list[str]:
    """Return the feature (non-label, non-identifier) column names produced by
    build_price_feature_row for this config: momentum_<w>d for each configured
    window, plus realized_vol_20d, eps_surprise, volume_zscore. Kept in sync
    with build_price_feature_row's momentum keys so callers never hardcode a
    window size that config.yaml could change.
    """
    return [f"momentum_{w}d" for w in cfg.momentum_windows_days] + [
        "realized_vol_20d",
        "eps_surprise",
        "volume_zscore",
    ]


def build_price_feature_row(
    price_df: pd.DataFrame, earnings_row: pd.Series, cfg: FeaturesPriceConfig
) -> dict:
    """Build one output row of price features + forward-return labels for a
    single ticker-quarter earnings event.

    `as_of_date` is derived as the last trading date strictly before
    `announcement_date`; every feature (momentum, volatility, volume z-score)
    only sees price rows up to that cutoff. `eps_surprise` is revealed exactly
    at `announcement_date` and does not depend on `as_of_date`. `fwd_return_*`
    are labels computed forward from `event_date` and may be NaN if the
    announcement is too recent for the full horizon to have occurred yet.

    Returns a dict with exactly the columns: ticker, quarter, announcement_date,
    announcement_time, event_date, as_of_date, momentum_<w>d for each window in
    cfg.momentum_windows_days, realized_vol_20d, eps_surprise, volume_zscore,
    fwd_return_<h>d for each horizon in cfg.forward_return_windows_days.
    """
    announcement_date = earnings_row["announcement_date"]
    as_of_date = _last_trading_date_before(price_df, announcement_date)

    asof_features = _compute_asof_dependent_features(price_df, as_of_date, cfg)
    eps_surprise = compute_eps_surprise(earnings_row["eps_actual"], earnings_row["eps_consensus"])
    forward_returns = _compute_forward_return_features(
        price_df, earnings_row["event_date"], cfg.forward_return_windows_days
    )

    row = {
        "ticker": earnings_row["ticker"],
        "quarter": earnings_row["quarter"],
        "announcement_date": announcement_date,
        "announcement_time": earnings_row["announcement_time"],
        "event_date": earnings_row["event_date"],
        "as_of_date": as_of_date,
    }
    for w in cfg.momentum_windows_days:
        row[f"momentum_{w}d"] = asof_features[f"momentum_{w}d"]
    row["realized_vol_20d"] = asof_features["realized_vol_20d"]
    row["eps_surprise"] = eps_surprise
    row["volume_zscore"] = asof_features["volume_zscore"]
    row.update(forward_returns)
    return row
