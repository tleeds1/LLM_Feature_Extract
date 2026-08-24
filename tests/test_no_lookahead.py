"""Unit tests for src/feature_engineering_price/lookahead_audit.py."""

from __future__ import annotations

from datetime import date

import pandas as pd

from src.feature_engineering_price.lookahead_audit import audit_no_lookahead


def make_audit_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "as_of_date": [date(2023, 1, 10), date(2023, 1, 15), date(2023, 1, 20)],
            "announcement_date": [date(2023, 1, 15), date(2023, 1, 15), date(2023, 1, 18)],
        }
    )


def test_clean_rows_produce_no_violations():
    df = make_audit_df()
    clean_subset = df.loc[df["as_of_date"] < df["announcement_date"]]
    assert audit_no_lookahead(clean_subset) == []


def test_violating_rows_are_flagged():
    df = make_audit_df()
    violating_subset = df.loc[df["as_of_date"] >= df["announcement_date"]]
    messages = audit_no_lookahead(violating_subset)
    assert len(messages) == len(violating_subset) == 2
    assert all(isinstance(message, str) and message for message in messages)


def test_full_dataframe_reports_only_the_violating_rows():
    df = make_audit_df()
    messages = audit_no_lookahead(df)
    assert len(messages) == 2
