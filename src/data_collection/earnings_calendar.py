"""I/O and event-date logic for the earnings calendar (announcement dates, EPS actual/consensus).

`data_available_at` is set equal to `announcement_date` because earnings-calendar
metadata (the fact and time of announcement, reported EPS) becomes public exactly
when the announcement happens.
"""

from __future__ import annotations

from datetime import date, time, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

from src.utils.io import read_parquet, write_parquet
from src.utils.logging_setup import get_logger
from src.utils.retry import with_backoff

logger = get_logger(__name__)

BEFORE_MARKET_OPEN = "before_market_open"
AFTER_MARKET_CLOSE = "after_market_close"

# yfinance's get_earnings_dates(limit=N) mixes upcoming and already-reported
# quarters; request extra rows so N reported quarters remain after filtering.
_UPCOMING_QUARTER_BUFFER = 4

_MARKET_OPEN_TIME = time(9, 30)
_NO_TIME_INFO = time(0, 0)
_WEEKEND_START_WEEKDAY = 5  # Monday=0 ... Sunday=6

EARNINGS_CALENDAR_COLUMNS = [
    "ticker",
    "quarter",
    "announcement_date",
    "announcement_time",
    "eps_actual",
    "eps_consensus",
    "event_date",
    "data_available_at",
]


def label_quarter(d: date) -> str:
    """Return the calendar-quarter label for d, e.g. date(2024, 2, 1) -> "2024Q1"."""
    quarter_number = (d.month - 1) // 3 + 1
    return f"{d.year}Q{quarter_number}"


def derive_event_date(
    announcement_date: date,
    announcement_time: str,
    trading_days: pd.DatetimeIndex | None = None,
) -> date:
    """Map an earnings announcement to the date its price impact is first tradeable.

    A before_market_open announcement is tradeable the same day; an
    after_market_close announcement is tradeable the next trading day. If
    trading_days is given, the next entry in it after announcement_date is used;
    otherwise the next trading day is approximated as the next weekday (Mon-Fri),
    since callers may not always have an exchange calendar on hand and this only
    misses market holidays, which are rare.

    Raises ValueError for an unrecognized announcement_time.
    """
    if announcement_time == BEFORE_MARKET_OPEN:
        return announcement_date
    if announcement_time != AFTER_MARKET_CLOSE:
        raise ValueError(f"Unknown announcement_time: {announcement_time!r}")
    if trading_days is not None:
        return _next_day_from_calendar(announcement_date, trading_days)
    return _next_weekday(announcement_date)


def _next_day_from_calendar(announcement_date: date, trading_days: pd.DatetimeIndex) -> date:
    later_days = trading_days[trading_days.date > announcement_date]
    if len(later_days) == 0:
        raise ValueError(f"No trading day after {announcement_date} in the given calendar")
    return later_days[0].date()


def _next_weekday(d: date) -> date:
    next_day = d + timedelta(days=1)
    while next_day.weekday() >= _WEEKEND_START_WEEKDAY:
        next_day += timedelta(days=1)
    return next_day


def fetch_earnings_calendar(
    ticker: str,
    num_quarters: int,
    max_retries: int,
    backoff_base_seconds: float,
) -> pd.DataFrame:
    """Fetch already-reported earnings dates/EPS for a ticker.

    Keeps only the most recent num_quarters rows with a non-null eps_actual.
    Columns: ticker, quarter, announcement_date, announcement_time, eps_actual,
    eps_consensus, event_date, data_available_at.

    Raises RuntimeError if yfinance returns no earnings dates after retries.
    """

    def _download() -> pd.DataFrame:
        raw = yf.Ticker(ticker).get_earnings_dates(limit=num_quarters + _UPCOMING_QUARTER_BUFFER)
        if raw is None or raw.empty:
            raise ValueError(f"yfinance returned no earnings dates for {ticker}")
        return raw

    raw = with_backoff(
        _download,
        max_retries=max_retries,
        base_delay_seconds=backoff_base_seconds,
        on_retry_context=f"fetch_earnings_calendar({ticker})",
    )
    return _build_earnings_frame(raw, ticker, num_quarters)


def _build_earnings_frame(raw: pd.DataFrame, ticker: str, num_quarters: int) -> pd.DataFrame:
    frame = raw.reset_index().rename(
        columns={
            "Earnings Date": "announcement_timestamp",
            "EPS Estimate": "eps_consensus",
            "Reported EPS": "eps_actual",
        }
    )
    frame["announcement_date"] = frame["announcement_timestamp"].dt.date
    frame["announcement_time"] = frame["announcement_timestamp"].apply(_classify_announcement_time)
    frame["quarter"] = frame["announcement_date"].apply(label_quarter)
    frame["event_date"] = frame.apply(
        lambda row: derive_event_date(row["announcement_date"], row["announcement_time"]),
        axis=1,
    )
    frame["data_available_at"] = frame["announcement_date"]
    frame["ticker"] = ticker

    reported = frame[frame["eps_actual"].notna()].sort_values("announcement_date", ascending=False)
    reported = reported.head(num_quarters).sort_values("announcement_date")
    return reported[EARNINGS_CALENDAR_COLUMNS].reset_index(drop=True)


def _classify_announcement_time(timestamp: pd.Timestamp) -> str:
    """Classify an earnings timestamp as before/after market hours.

    Defaults to after_market_close whenever the time-of-day is missing (exactly
    midnight) or falls at/after market open: guessing before_market_open
    incorrectly would move the event window earlier and risk look-ahead, while
    defaulting to after_market_close only ever pushes it later, which is safe.
    """
    local_time = timestamp.time()
    if local_time != _NO_TIME_INFO and local_time < _MARKET_OPEN_TIME:
        return BEFORE_MARKET_OPEN
    return AFTER_MARKET_CLOSE


def save_earnings_calendar(df: pd.DataFrame, raw_dir: Path) -> Path:
    """Persist the combined earnings calendar to {raw_dir}/earnings_calendar.parquet."""
    out_path = Path(raw_dir) / "earnings_calendar.parquet"
    write_parquet(df, out_path)
    return out_path


def load_earnings_calendar(raw_dir: Path) -> pd.DataFrame:
    """Read back the combined earnings calendar parquet.

    Raises FileNotFoundError if it has not been saved yet.
    """
    return read_parquet(Path(raw_dir) / "earnings_calendar.parquet")
