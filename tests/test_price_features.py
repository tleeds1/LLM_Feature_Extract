"""Unit tests for src/feature_engineering_price/*.

Uses hand-constructed synthetic price series (linear close/volume) so expected
values can be cross-checked with a simple independent pandas calculation in
each test, rather than duplicating the implementation under test.
"""

from __future__ import annotations

import math
from datetime import date, timedelta

import pandas as pd
import pytest

from src.feature_engineering_price.eps_surprise import compute_eps_surprise
from src.feature_engineering_price.feature_builder import build_price_feature_row
from src.feature_engineering_price.labels import compute_forward_return
from src.feature_engineering_price.momentum import compute_momentum
from src.feature_engineering_price.normalization import cross_sectional_rank, cross_sectional_zscore
from src.feature_engineering_price.volatility import compute_realized_volatility
from src.feature_engineering_price.volume_zscore import compute_volume_zscore
from src.utils.config import FeaturesPriceConfig

N_ROWS = 100
START_DATE = date(2023, 1, 2)


def make_price_df(ticker: str = "AAPL") -> pd.DataFrame:
    dates = [START_DATE + timedelta(days=i) for i in range(N_ROWS)]
    close = [100.0 + i for i in range(N_ROWS)]
    volume = [1_000_000 + 1_000 * i for i in range(N_ROWS)]
    return pd.DataFrame(
        {
            "ticker": ticker,
            "date": dates,
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "adj_close": close,
            "volume": volume,
        }
    )


def test_compute_momentum_normal_case():
    price_df = make_price_df()
    as_of = price_df["date"].iloc[50]
    result = compute_momentum(price_df, as_of, window_days=5)
    expected = (price_df["close"].iloc[50] - price_df["close"].iloc[45]) / price_df["close"].iloc[
        45
    ]
    assert math.isclose(result, expected)


def test_compute_momentum_insufficient_history_returns_nan():
    price_df = make_price_df()
    as_of = price_df["date"].iloc[3]
    result = compute_momentum(price_df, as_of, window_days=5)
    assert math.isnan(result)


def test_compute_realized_volatility_normal_case():
    price_df = make_price_df()
    as_of = price_df["date"].iloc[50]
    result = compute_realized_volatility(price_df, as_of, window_days=20)

    history = price_df.loc[price_df["date"] <= as_of].sort_values("date")
    returns = history["close"].pct_change().dropna()
    expected = returns.iloc[-20:].std()
    assert math.isclose(result, expected)


def test_compute_realized_volatility_insufficient_history_returns_nan():
    price_df = make_price_df()
    as_of = price_df["date"].iloc[10]
    result = compute_realized_volatility(price_df, as_of, window_days=20)
    assert math.isnan(result)


def test_compute_eps_surprise_normal_case():
    result = compute_eps_surprise(eps_actual=1.10, eps_consensus=1.00)
    assert math.isclose(result, 0.10)


def test_compute_eps_surprise_zero_consensus_returns_nan():
    result = compute_eps_surprise(eps_actual=1.0, eps_consensus=0.0)
    assert math.isnan(result)


def test_compute_volume_zscore_normal_case():
    price_df = make_price_df()
    as_of = price_df["date"].iloc[50]
    result = compute_volume_zscore(price_df, as_of, window_days=20)

    history = price_df.loc[price_df["date"] <= as_of].sort_values("date")
    current_volume = history["volume"].iloc[-1]
    trailing = history["volume"].iloc[:-1].iloc[-20:]
    expected = (current_volume - trailing.mean()) / trailing.std()
    assert math.isclose(result, expected)


def test_compute_volume_zscore_insufficient_history_returns_nan():
    price_df = make_price_df()
    as_of = price_df["date"].iloc[5]
    result = compute_volume_zscore(price_df, as_of, window_days=20)
    assert math.isnan(result)


def test_compute_volume_zscore_zero_variance_returns_nan():
    price_df = make_price_df()
    price_df.loc[:50, "volume"] = 1_000_000
    as_of = price_df["date"].iloc[50]
    result = compute_volume_zscore(price_df, as_of, window_days=20)
    assert math.isnan(result)


def test_compute_forward_return_normal_case():
    price_df = make_price_df()
    event_date = price_df["date"].iloc[50]
    result = compute_forward_return(price_df, event_date, horizon_trading_days=5)
    expected = (price_df["close"].iloc[55] - price_df["close"].iloc[50]) / price_df["close"].iloc[
        50
    ]
    assert math.isclose(result, expected)


def test_compute_forward_return_insufficient_future_data_returns_nan():
    price_df = make_price_df()
    event_date = price_df["date"].iloc[97]
    result = compute_forward_return(price_df, event_date, horizon_trading_days=5)
    assert math.isnan(result)


def test_compute_forward_return_missing_event_date_returns_nan():
    price_df = make_price_df()
    missing_date = price_df["date"].iloc[50] + timedelta(days=1000)
    result = compute_forward_return(price_df, missing_date, horizon_trading_days=5)
    assert math.isnan(result)


def test_cross_sectional_zscore_multi_member_group():
    df = pd.DataFrame(
        {
            "ticker": ["A", "B", "C", "D", "E"],
            "group": ["g1", "g1", "g1", "g1", "g2"],
            "value": [1.0, 2.0, 3.0, 4.0, 100.0],
        }
    )
    result = cross_sectional_zscore(df, "value", "group")

    g1_values = pd.Series([1.0, 2.0, 3.0, 4.0])
    g1_std = g1_values.std()
    expected_g1 = (g1_values - g1_values.mean()) / g1_std
    assert result.iloc[:4].tolist() == pytest.approx(expected_g1.tolist())


def test_cross_sectional_zscore_single_member_group_is_zero():
    df = pd.DataFrame(
        {
            "ticker": ["A", "B", "E"],
            "group": ["g1", "g1", "g2"],
            "value": [1.0, 2.0, 100.0],
        }
    )
    result = cross_sectional_zscore(df, "value", "group")
    assert result.iloc[2] == 0.0


def test_cross_sectional_rank():
    df = pd.DataFrame(
        {
            "ticker": ["A", "B", "C", "D", "E"],
            "group": ["g1", "g1", "g1", "g1", "g2"],
            "value": [1.0, 2.0, 3.0, 4.0, 100.0],
        }
    )
    result = cross_sectional_rank(df, "value", "group")
    assert result.iloc[:4].tolist() == pytest.approx([0.25, 0.5, 0.75, 1.0])
    assert result.iloc[4] == pytest.approx(1.0)


def test_build_price_feature_row_output_columns_match_contract():
    price_df = make_price_df()
    announcement_date = price_df["date"].iloc[70]
    earnings_row = pd.Series(
        {
            "ticker": "AAPL",
            "quarter": "2023Q1",
            "announcement_date": announcement_date,
            "announcement_time": "before_market_open",
            "event_date": announcement_date,
            "eps_actual": 1.10,
            "eps_consensus": 1.00,
        }
    )
    cfg = FeaturesPriceConfig(
        momentum_windows_days=[5, 20, 60],
        volatility_window_days=20,
        volume_zscore_window_days=20,
        forward_return_windows_days=[1, 5],
    )

    row = build_price_feature_row(price_df, earnings_row, cfg)

    expected_columns = {
        "ticker",
        "quarter",
        "announcement_date",
        "announcement_time",
        "event_date",
        "as_of_date",
        "momentum_5d",
        "momentum_20d",
        "momentum_60d",
        "realized_vol_20d",
        "eps_surprise",
        "volume_zscore",
        "fwd_return_1d",
        "fwd_return_5d",
    }
    assert set(row.keys()) == expected_columns
    assert row["as_of_date"] == price_df["date"].iloc[69]
    assert math.isclose(row["eps_surprise"], 0.10)
    assert math.isclose(row["momentum_5d"], compute_momentum(price_df, row["as_of_date"], 5))
