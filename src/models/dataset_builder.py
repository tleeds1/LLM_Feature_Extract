"""Build the merged model dataset (price + LLM features) and fold-safe scaling.

Merge/read is I/O; `fit_transform_train_test` is business logic kept here because
it operates directly on the frames this module produces.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.feature_engineering_price.lookahead_audit import audit_no_lookahead
from src.utils.io import read_parquet
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)

MERGE_KEYS = ["ticker", "quarter"]
TARGET_COL = "fwd_return_5d"


class LookaheadViolationError(Exception):
    """Raised when the merged model dataset fails the no-look-ahead audit."""


def build_model_dataset(price_features_path: Path, llm_features_path: Path) -> pd.DataFrame:
    """Inner-join price and LLM feature tables on (ticker, quarter), audit the
    result for look-ahead bias, and drop rows with no usable label.

    Raises LookaheadViolationError if `audit_no_lookahead` reports any
    violations — this pipeline never proceeds on a detected look-ahead leak.
    Rows where TARGET_COL is NaN (the earnings event is too recent for the
    full forward-return horizon to have occurred yet — see
    feature_builder.build_price_feature_row) are dropped rather than passed
    to training, which cannot fit or score against a missing label.
    """
    price_df = read_parquet(price_features_path)
    llm_df = read_parquet(llm_features_path)

    merged_df = price_df.merge(llm_df, on=MERGE_KEYS, how="inner")
    logger.info(
        "Merged dataset: %d price rows, %d llm rows -> %d joined rows",
        len(price_df),
        len(llm_df),
        len(merged_df),
    )

    violations = audit_no_lookahead(merged_df)
    if violations:
        raise LookaheadViolationError(
            f"No-look-ahead audit failed with {len(violations)} violation(s): {violations}"
        )

    has_label = merged_df[TARGET_COL].notna()
    if not has_label.all():
        dropped = merged_df.loc[~has_label, ["ticker", "quarter"]]
        logger.info(
            "Dropping %d/%d row(s) with no %s label yet (event too recent): %s",
            len(dropped),
            len(merged_df),
            TARGET_COL,
            list(dropped.itertuples(index=False, name=None)),
        )
    return merged_df.loc[has_label].reset_index(drop=True)


def fit_transform_train_test(
    train_df: pd.DataFrame, test_df: pd.DataFrame, feature_cols: list[str]
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Fit a StandardScaler on train_df[feature_cols] only, then transform both
    train_df and test_df with it — the scaler never sees test-fold data.
    """
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_df[feature_cols])
    test_scaled = scaler.transform(test_df[feature_cols])
    return train_scaled, test_scaled, scaler
