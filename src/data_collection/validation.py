"""Pure validation checks for collected price data. No I/O — DataFrames in, results out."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

DEFAULT_MAX_GAP_CALENDAR_DAYS = 10


@dataclass
class ValidationResult:
    is_valid: bool
    message: str


def check_no_duplicate_dates(df: pd.DataFrame, date_col: str = "date") -> ValidationResult:
    """Fail if date_col contains any duplicate values."""
    duplicate_dates = sorted(df.loc[df[date_col].duplicated(), date_col].unique())
    if not duplicate_dates:
        return ValidationResult(is_valid=True, message="No duplicate dates found.")
    return ValidationResult(
        is_valid=False,
        message=f"Found {len(duplicate_dates)} duplicate date(s): {duplicate_dates}",
    )


def check_no_abnormal_gaps(
    df: pd.DataFrame,
    date_col: str = "date",
    max_gap_calendar_days: int = DEFAULT_MAX_GAP_CALENDAR_DAYS,
) -> ValidationResult:
    """Fail if any gap between consecutive sorted dates exceeds max_gap_calendar_days.

    A weekend or short holiday produces a gap of a few calendar days and is
    expected; only a longer gap (missing weeks of data) should fail this check.
    """
    sorted_dates = pd.to_datetime(df[date_col]).sort_values().reset_index(drop=True)
    if len(sorted_dates) < 2:
        return ValidationResult(is_valid=True, message="Fewer than 2 rows; no gaps to check.")

    gaps_days = sorted_dates.diff().dt.days.dropna()
    max_gap = int(gaps_days.max())
    if max_gap <= max_gap_calendar_days:
        return ValidationResult(is_valid=True, message=f"Largest gap is {max_gap} day(s).")

    worst_gap_index = gaps_days.idxmax()
    gap_start = sorted_dates[worst_gap_index - 1].date()
    gap_end = sorted_dates[worst_gap_index].date()
    return ValidationResult(
        is_valid=False,
        message=f"Abnormal gap of {max_gap} day(s) found between {gap_start} and {gap_end}.",
    )


def validate_price_coverage(
    df: pd.DataFrame,
    expected_start: date,
    expected_end: date,
    max_missing_pct: float,
    date_col: str = "date",
) -> ValidationResult:
    """Fail if the fraction of missing expected business days exceeds max_missing_pct.

    Expected trading days are approximated as business days (Mon-Fri) between
    expected_start and expected_end; this over-counts market holidays slightly
    but avoids an exchange-calendar dependency for a coarse coverage check.
    """
    expected_trading_days = pd.bdate_range(start=expected_start, end=expected_end)
    expected_count = len(expected_trading_days)
    if expected_count == 0:
        return ValidationResult(is_valid=True, message="No expected trading days in range.")

    actual_count = df[date_col].nunique()
    missing_pct = max(0.0, (expected_count - actual_count) / expected_count)
    is_valid = missing_pct <= max_missing_pct
    message = (
        f"Missing {missing_pct:.1%} of expected trading days (threshold {max_missing_pct:.1%})."
    )
    return ValidationResult(is_valid=is_valid, message=message)
