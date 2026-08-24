"""Cross-sectional normalization of a feature across tickers within the same group
(e.g. same event date or quarter), to avoid scale bias between tickers.
"""

from __future__ import annotations

import pandas as pd


def cross_sectional_zscore(df: pd.DataFrame, value_col: str, group_col: str) -> pd.Series:
    """Return (x - group_mean) / group_std for each row, computed within its
    `group_col` group.

    A group with zero variance or a single member has no meaningful spread to
    normalize against, so its members get 0.0 rather than a division by zero.
    """
    grouped = df.groupby(group_col)[value_col]
    group_mean = grouped.transform("mean")
    group_std = grouped.transform("std")
    zscore = (df[value_col] - group_mean) / group_std
    return zscore.where(group_std > 0, 0.0)


def cross_sectional_rank(df: pd.DataFrame, value_col: str, group_col: str) -> pd.Series:
    """Return each row's percentile rank in [0, 1] of `value_col` within its
    `group_col` group.
    """
    return df.groupby(group_col)[value_col].rank(pct=True)
