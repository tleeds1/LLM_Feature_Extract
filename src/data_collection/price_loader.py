"""I/O layer for daily OHLCV price history: fetch via yfinance, persist to parquet."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import yfinance as yf

from src.utils.io import read_parquet, write_parquet
from src.utils.logging_setup import get_logger
from src.utils.retry import with_backoff

logger = get_logger(__name__)

PRICE_COLUMNS = ["ticker", "date", "open", "high", "low", "close", "adj_close", "volume"]

_YFINANCE_COLUMN_MAP = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
}


def fetch_price_history(
    ticker: str,
    start: date,
    end: date,
    max_retries: int,
    backoff_base_seconds: float,
) -> pd.DataFrame:
    """Download daily OHLCV history for one ticker over [start, end).

    Retries transient yfinance failures (including an empty response) with
    exponential backoff. Columns: ticker, date, open, high, low, close,
    adj_close, volume, sorted by date.

    Raises RuntimeError if yfinance returns no rows after retries are exhausted,
    or if the response is missing an expected column.
    """

    def _download() -> pd.DataFrame:
        raw = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
        if raw is None or raw.empty:
            raise ValueError(f"yfinance returned no price rows for {ticker}")
        return raw

    raw = with_backoff(
        _download,
        max_retries=max_retries,
        base_delay_seconds=backoff_base_seconds,
        on_retry_context=f"fetch_price_history({ticker})",
    )
    return _normalize_price_frame(raw, ticker)


def _normalize_price_frame(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    frame = raw.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    frame = frame.rename(columns=_YFINANCE_COLUMN_MAP)
    frame = frame.reset_index().rename(columns={"Date": "date"})
    frame["date"] = pd.to_datetime(frame["date"]).dt.date
    frame["ticker"] = ticker

    missing_columns = set(PRICE_COLUMNS) - set(frame.columns)
    if missing_columns:
        raise RuntimeError(
            f"yfinance response for {ticker} missing expected columns: {missing_columns}"
        )
    return frame[PRICE_COLUMNS].sort_values("date").reset_index(drop=True)


def save_price_history(df: pd.DataFrame, ticker: str, raw_dir: Path) -> Path:
    """Persist a ticker's normalized price history to {raw_dir}/prices/{ticker}.parquet."""
    out_path = Path(raw_dir) / "prices" / f"{ticker}.parquet"
    write_parquet(df, out_path)
    return out_path


def load_price_history(ticker: str, raw_dir: Path) -> pd.DataFrame:
    """Read back a previously saved price history parquet for ticker.

    Raises FileNotFoundError if no parquet has been saved for this ticker yet.
    """
    return read_parquet(Path(raw_dir) / "prices" / f"{ticker}.parquet")
