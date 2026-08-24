"""Unit tests for src/data_collection: price_loader, earnings_calendar, validation.

Network calls are never made: yfinance.download / yfinance.Ticker are patched with
canned DataFrames so tests are deterministic and offline.
"""

from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.data_collection.earnings_calendar import (
    AFTER_MARKET_CLOSE,
    BEFORE_MARKET_OPEN,
    EARNINGS_CALENDAR_COLUMNS,
    derive_event_date,
    fetch_earnings_calendar,
    label_quarter,
    load_earnings_calendar,
    save_earnings_calendar,
)
from src.data_collection.price_loader import (
    PRICE_COLUMNS,
    fetch_price_history,
    load_price_history,
    save_price_history,
)
from src.data_collection.validation import (
    ValidationResult,
    check_no_abnormal_gaps,
    check_no_duplicate_dates,
    validate_price_coverage,
)

FAST_RETRY_KWARGS = {"max_retries": 0, "backoff_base_seconds": 0.01}


def _canned_price_frame() -> pd.DataFrame:
    index = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"], name="Date")
    return pd.DataFrame(
        {
            "Open": [10.0, 11.0, 12.0],
            "High": [10.5, 11.5, 12.5],
            "Low": [9.5, 10.5, 11.5],
            "Close": [10.2, 11.2, 12.2],
            "Adj Close": [10.1, 11.1, 12.1],
            "Volume": [1000, 1100, 1200],
        },
        index=index,
    )


class TestFetchPriceHistory:
    def test_returns_expected_schema(self) -> None:
        with patch(
            "src.data_collection.price_loader.yf.download",
            return_value=_canned_price_frame(),
        ):
            result = fetch_price_history(
                "AAPL", date(2024, 1, 1), date(2024, 1, 5), **FAST_RETRY_KWARGS
            )

        assert list(result.columns) == PRICE_COLUMNS
        assert (result["ticker"] == "AAPL").all()
        assert all(isinstance(d, date) for d in result["date"])
        assert result["date"].is_monotonic_increasing
        assert len(result) == 3

    def test_raises_when_yfinance_returns_empty_after_retries(self) -> None:
        with patch(
            "src.data_collection.price_loader.yf.download",
            return_value=pd.DataFrame(),
        ):
            with pytest.raises(Exception, match="no price rows"):
                fetch_price_history("AAPL", date(2024, 1, 1), date(2024, 1, 5), **FAST_RETRY_KWARGS)


class TestPriceHistoryRoundTrip:
    def test_save_then_load_returns_same_data(self, tmp_path) -> None:
        df = pd.DataFrame(
            {
                "ticker": ["AAPL", "AAPL"],
                "date": [date(2024, 1, 2), date(2024, 1, 3)],
                "open": [10.0, 11.0],
                "high": [10.5, 11.5],
                "low": [9.5, 10.5],
                "close": [10.2, 11.2],
                "adj_close": [10.1, 11.1],
                "volume": [1000, 1100],
            }
        )

        saved_path = save_price_history(df, "AAPL", tmp_path)
        loaded = load_price_history("AAPL", tmp_path)

        assert saved_path == tmp_path / "prices" / "AAPL.parquet"
        pd.testing.assert_frame_equal(loaded, df)


class TestLabelQuarter:
    @pytest.mark.parametrize(
        ("d", "expected"),
        [
            (date(2024, 2, 10), "2024Q1"),
            (date(2024, 4, 1), "2024Q2"),
            (date(2024, 9, 30), "2024Q3"),
            (date(2024, 12, 31), "2024Q4"),
        ],
    )
    def test_maps_month_to_quarter(self, d: date, expected: str) -> None:
        assert label_quarter(d) == expected


class TestDeriveEventDate:
    def test_before_market_open_is_same_day(self) -> None:
        announcement_date = date(2024, 5, 15)
        assert derive_event_date(announcement_date, BEFORE_MARKET_OPEN) == announcement_date

    def test_after_market_close_moves_to_next_weekday(self) -> None:
        friday = date(2024, 5, 17)
        assert derive_event_date(friday, AFTER_MARKET_CLOSE) == date(2024, 5, 20)

    def test_after_market_close_uses_trading_days_calendar_when_given(self) -> None:
        announcement_date = date(2024, 5, 15)
        trading_days = pd.DatetimeIndex(["2024-05-15", "2024-05-16", "2024-05-20"])
        result = derive_event_date(announcement_date, AFTER_MARKET_CLOSE, trading_days)
        assert result == date(2024, 5, 16)

    def test_unknown_announcement_time_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown announcement_time"):
            derive_event_date(date(2024, 5, 15), "midday")


def _canned_earnings_frame() -> pd.DataFrame:
    index = pd.DatetimeIndex(
        [
            "2025-04-30 08:00",  # future quarter, not yet reported -> excluded
            "2025-01-30 09:00",  # before market open
            "2024-10-30 16:30",  # after market close
            "2024-07-31 00:00",  # no time info -> defaults after market close
            "2024-04-30 08:00",  # before market open
        ],
        tz="America/New_York",
        name="Earnings Date",
    )
    return pd.DataFrame(
        {
            "EPS Estimate": [2.0, 2.4, 2.1, 1.9, 1.7],
            "Reported EPS": [float("nan"), 2.5, 2.2, 2.0, 1.8],
            "Surprise(%)": [float("nan"), 0.04, 0.05, 0.05, 0.06],
        },
        index=index,
    )


class TestFetchEarningsCalendar:
    def test_returns_expected_schema_and_filters_reported_quarters(self) -> None:
        mock_ticker = MagicMock()
        mock_ticker.get_earnings_dates.return_value = _canned_earnings_frame()

        with patch("src.data_collection.earnings_calendar.yf.Ticker", return_value=mock_ticker):
            result = fetch_earnings_calendar("AAPL", num_quarters=3, **FAST_RETRY_KWARGS)

        assert list(result.columns) == EARNINGS_CALENDAR_COLUMNS
        assert len(result) == 3
        assert (result["ticker"] == "AAPL").all()
        assert result["eps_actual"].notna().all()
        assert (result["data_available_at"] == result["announcement_date"]).all()
        assert result["announcement_date"].is_monotonic_increasing

        by_time = result.set_index("announcement_date")["announcement_time"]
        assert by_time[date(2025, 1, 30)] == BEFORE_MARKET_OPEN
        assert by_time[date(2024, 10, 30)] == AFTER_MARKET_CLOSE
        assert by_time[date(2024, 7, 31)] == AFTER_MARKET_CLOSE

    def test_raises_when_yfinance_returns_none_after_retries(self) -> None:
        mock_ticker = MagicMock()
        mock_ticker.get_earnings_dates.return_value = None

        with patch("src.data_collection.earnings_calendar.yf.Ticker", return_value=mock_ticker):
            with pytest.raises(Exception, match="no earnings dates"):
                fetch_earnings_calendar("AAPL", num_quarters=3, **FAST_RETRY_KWARGS)


class TestEarningsCalendarRoundTrip:
    def test_save_then_load_returns_same_data(self, tmp_path) -> None:
        df = pd.DataFrame(
            {
                "ticker": ["AAPL"],
                "quarter": ["2024Q1"],
                "announcement_date": [date(2024, 1, 30)],
                "announcement_time": [BEFORE_MARKET_OPEN],
                "eps_actual": [2.1],
                "eps_consensus": [2.0],
                "event_date": [date(2024, 1, 30)],
                "data_available_at": [date(2024, 1, 30)],
            }
        )

        save_earnings_calendar(df, tmp_path)
        loaded = load_earnings_calendar(tmp_path)

        pd.testing.assert_frame_equal(loaded, df)


class TestCheckNoDuplicateDates:
    def test_passes_with_unique_dates(self) -> None:
        df = pd.DataFrame({"date": [date(2024, 1, 2), date(2024, 1, 3)]})
        result = check_no_duplicate_dates(df)
        assert result == ValidationResult(is_valid=True, message=result.message)

    def test_fails_with_duplicate_dates(self) -> None:
        df = pd.DataFrame({"date": [date(2024, 1, 2), date(2024, 1, 2), date(2024, 1, 3)]})
        result = check_no_duplicate_dates(df)
        assert result.is_valid is False
        assert "2024, 1, 2" in result.message


class TestCheckNoAbnormalGaps:
    def test_normal_weekend_gap_not_flagged(self) -> None:
        df = pd.DataFrame({"date": [date(2024, 5, 17), date(2024, 5, 20)]})  # Friday -> Monday
        result = check_no_abnormal_gaps(df)
        assert result.is_valid is True

    def test_multi_week_gap_is_flagged(self) -> None:
        df = pd.DataFrame({"date": [date(2024, 1, 2), date(2024, 1, 25)]})  # 23-day gap
        result = check_no_abnormal_gaps(df)
        assert result.is_valid is False
        assert "23 day" in result.message

    def test_custom_threshold_is_respected(self) -> None:
        df = pd.DataFrame({"date": [date(2024, 1, 2), date(2024, 1, 8)]})  # 6-day gap
        assert check_no_abnormal_gaps(df, max_gap_calendar_days=10).is_valid is True
        assert check_no_abnormal_gaps(df, max_gap_calendar_days=5).is_valid is False


class TestValidatePriceCoverage:
    def test_passes_when_missing_pct_under_threshold(self) -> None:
        business_days = pd.bdate_range(start="2024-01-01", end="2024-01-31")
        df = pd.DataFrame({"date": business_days[:-1]})  # missing 1 of ~23 days

        result = validate_price_coverage(
            df,
            expected_start=date(2024, 1, 1),
            expected_end=date(2024, 1, 31),
            max_missing_pct=0.10,
        )
        assert result.is_valid is True

    def test_fails_when_missing_pct_over_threshold(self) -> None:
        business_days = pd.bdate_range(start="2024-01-01", end="2024-01-31")
        df = pd.DataFrame({"date": business_days[:5]})  # most days missing

        result = validate_price_coverage(
            df,
            expected_start=date(2024, 1, 1),
            expected_end=date(2024, 1, 31),
            max_missing_pct=0.10,
        )
        assert result.is_valid is False
