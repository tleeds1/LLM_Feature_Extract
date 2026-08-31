from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.models.train import (
    PREDICTION_COLUMNS,
    _split_fold_rows,
    train_baseline_and_augmented,
    train_final_augmented_model,
)
from src.models.walk_forward import WalkForwardFold, generate_walk_forward_folds
from src.utils.config import ModelConfig

BASELINE_COLS = [
    "momentum_5d",
    "momentum_20d",
    "momentum_60d",
    "realized_vol_20d",
    "eps_surprise",
    "volume_zscore",
]
LLM_COLS = ["prepared_remarks_tone_score", "qa_section_hedging_ratio"]

TICKERS = ["AAA", "BBB", "CCC", "DDD", "EEE"]
QUARTERS = ["2023Q1", "2023Q2", "2023Q3", "2023Q4", "2024Q1", "2024Q2"]

# 90 calendar days apart, comfortably clear of the default 7-day embargo once
# per-ticker offsets (below) are added.
QUARTER_BASE_DATE = {
    quarter: date(2023, 1, 1) + timedelta(days=90 * i) for i, quarter in enumerate(QUARTERS)
}


def _build_synthetic_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    row_index = 0
    for quarter in QUARTERS:
        for ticker_index, ticker in enumerate(TICKERS):
            # Alternate the true sign deterministically so every quarter has
            # both classes present, with small noise layered on top as signal.
            sign = 1.0 if row_index % 2 == 0 else -1.0
            noise = rng.normal(scale=0.001)
            row = {
                "ticker": ticker,
                "quarter": quarter,
                "event_date": QUARTER_BASE_DATE[quarter] + timedelta(days=3 * ticker_index),
                "momentum_5d": rng.normal(),
                "momentum_20d": rng.normal(),
                "momentum_60d": rng.normal(),
                "realized_vol_20d": abs(rng.normal()),
                "eps_surprise": rng.normal(),
                "volume_zscore": rng.normal(),
                "prepared_remarks_tone_score": rng.normal(),
                "qa_section_hedging_ratio": rng.uniform(0, 1),
                "fwd_return_5d": sign * 0.02 + noise,
            }
            rows.append(row)
            row_index += 1
    return pd.DataFrame(rows)


def _tiny_model_config(embargo_days: int = 7) -> ModelConfig:
    return ModelConfig(
        seed=42,
        min_train_quarters=3,
        embargo_days=embargo_days,
        xgboost_param_grid={"max_depth": [2], "n_estimators": [50], "learning_rate": [0.1]},
        ridge_param_grid={"alpha": [1.0]},
        cv_splits=2,
    )


def test_train_baseline_and_augmented_produces_expected_columns_and_variants():
    dataset_df = _build_synthetic_dataset()
    model_cfg = _tiny_model_config()
    folds = generate_walk_forward_folds(QUARTERS, model_cfg.min_train_quarters)

    predictions_df = train_baseline_and_augmented(
        dataset_df, folds, BASELINE_COLS, LLM_COLS, model_cfg
    )

    assert list(predictions_df.columns) == PREDICTION_COLUMNS
    assert set(predictions_df["model_variant"].unique()) == {"baseline", "augmented"}

    first_fold_quarter = folds[0].test_quarter
    fold_rows = predictions_df.loc[predictions_df["fold_test_quarter"] == first_fold_quarter]
    assert set(fold_rows["model_variant"]) == {"baseline", "augmented"}


def test_train_baseline_and_augmented_predictions_are_finite():
    dataset_df = _build_synthetic_dataset()
    model_cfg = _tiny_model_config()
    folds = generate_walk_forward_folds(QUARTERS, model_cfg.min_train_quarters)

    predictions_df = train_baseline_and_augmented(
        dataset_df, folds, BASELINE_COLS, LLM_COLS, model_cfg
    )

    assert len(predictions_df) > 0
    assert np.isfinite(predictions_df["y_pred_direction_proba"]).all()
    assert np.isfinite(predictions_df["y_pred_return"]).all()
    assert np.isfinite(predictions_df["y_true_return"]).all()


def test_train_final_augmented_model_fits_on_full_dataset():
    dataset_df = _build_synthetic_dataset()
    model_cfg = _tiny_model_config()
    feature_cols = BASELINE_COLS + LLM_COLS

    model, X = train_final_augmented_model(dataset_df, feature_cols, model_cfg)

    assert list(X.columns) == feature_cols
    assert len(X) == len(dataset_df)
    predictions = model.predict_proba(X.to_numpy())[:, 1]
    assert np.isfinite(predictions).all()


def test_split_fold_rows_purges_train_events_near_the_test_boundary():
    # Regression test for the missing purge/embargo gap: an event announced
    # within embargo_days of the test quarter's earliest event has its
    # fwd_return_5d label window overlap into the test period, so it must be
    # dropped from train even though its quarter label is a train quarter.
    dataset_df = pd.DataFrame(
        {
            "ticker": ["AAA", "BBB", "CCC"],
            "quarter": ["2023Q1", "2023Q1", "2023Q2"],
            "event_date": [date(2023, 3, 20), date(2023, 3, 27), date(2023, 4, 1)],
        }
    )
    fold = WalkForwardFold(train_quarters=("2023Q1",), test_quarter="2023Q2")

    train_df, test_df = _split_fold_rows(dataset_df, fold, embargo_days=7)

    # AAA (Mar 20) is >7 days before the test quarter's earliest event (Apr 1);
    # BBB (Mar 27) is within 7 days of it and must be purged.
    assert list(train_df["ticker"]) == ["AAA"]
    assert list(test_df["ticker"]) == ["CCC"]


def test_split_fold_rows_embargo_zero_disables_purging():
    dataset_df = pd.DataFrame(
        {
            "ticker": ["AAA", "BBB"],
            "quarter": ["2023Q1", "2023Q2"],
            "event_date": [date(2023, 3, 31), date(2023, 4, 1)],
        }
    )
    fold = WalkForwardFold(train_quarters=("2023Q1",), test_quarter="2023Q2")

    train_df, _ = _split_fold_rows(dataset_df, fold, embargo_days=0)

    assert list(train_df["ticker"]) == ["AAA"]
