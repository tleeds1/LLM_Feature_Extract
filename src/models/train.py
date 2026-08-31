"""Train baseline and augmented models per walk-forward fold and collect predictions.

Orchestration layer: wires together fold splitting (walk_forward), fold-safe
scaling (dataset_builder), and the two algorithms specified in the guideline
(XGBoost for direction, Ridge for magnitude) so both variants see identical
folds, grids, and seed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from xgboost import XGBClassifier

from src.models.dataset_builder import TARGET_COL, fit_transform_train_test
from src.models.walk_forward import WalkForwardFold
from src.utils.config import ModelConfig
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)

MODEL_VARIANTS = ("baseline", "augmented")

PREDICTION_COLUMNS = [
    "ticker",
    "quarter",
    "fold_test_quarter",
    "model_variant",
    "y_true_direction",
    "y_true_return",
    "y_pred_direction_proba",
    "y_pred_return",
]


def train_baseline_and_augmented(
    dataset_df: pd.DataFrame,
    folds: list[WalkForwardFold],
    baseline_cols: list[str],
    llm_cols: list[str],
    model_cfg: ModelConfig,
) -> pd.DataFrame:
    """Fit baseline and augmented XGBoost/Ridge models on every walk-forward fold
    and return one row per test-fold event per variant, with columns
    `PREDICTION_COLUMNS`.

    Both variants use identical algorithms, grids, CV scheme, and seed
    (`model_cfg`) so results are directly comparable — they differ only in
    `feature_cols` (augmented = baseline_cols + llm_cols).
    """
    fold_results = []
    for fold in folds:
        train_df, test_df = _split_fold_rows(dataset_df, fold, model_cfg.embargo_days)
        for variant in MODEL_VARIANTS:
            feature_cols = _feature_cols_for_variant(variant, baseline_cols, llm_cols)
            result = _train_one_fold_variant(
                train_df, test_df, feature_cols, model_cfg, fold, variant
            )
            if result is not None:
                fold_results.append(result)

    if not fold_results:
        logger.warning("No fold/variant combination produced predictions")
        return pd.DataFrame(columns=PREDICTION_COLUMNS)
    return pd.concat(fold_results, ignore_index=True)


def _feature_cols_for_variant(
    variant: str, baseline_cols: list[str], llm_cols: list[str]
) -> list[str]:
    if variant == "augmented":
        return baseline_cols + llm_cols
    return baseline_cols


def _split_fold_rows(
    dataset_df: pd.DataFrame, fold: WalkForwardFold, embargo_days: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataset_df into this fold's train/test rows, purging train rows
    whose event_date falls within embargo_days of the test quarter's earliest
    event_date. Without this, an event announced near the quarter boundary has
    its fwd_return_5d label window overlap into the test period, leaking
    test-period price action into a "train" label (see config.yaml's
    model.embargo_days comment).
    """
    train_mask = dataset_df["quarter"].isin(fold.train_quarters)
    test_mask = dataset_df["quarter"] == fold.test_quarter
    test_df = dataset_df.loc[test_mask].reset_index(drop=True)

    if embargo_days > 0 and not test_df.empty:
        test_start = pd.to_datetime(test_df["event_date"]).min()
        embargo_cutoff = test_start - pd.Timedelta(days=embargo_days)
        train_mask &= pd.to_datetime(dataset_df["event_date"]) <= embargo_cutoff

    train_df = dataset_df.loc[train_mask].reset_index(drop=True)
    return train_df, test_df


def _fit_with_grid_search(
    estimator: BaseEstimator,
    param_grid: dict[str, list],
    cv_splits: int,
    X: np.ndarray,
    y: np.ndarray,
) -> BaseEstimator:
    search = GridSearchCV(estimator, param_grid, cv=TimeSeriesSplit(n_splits=cv_splits))
    search.fit(X, y)
    return search.best_estimator_


def _train_one_fold_variant(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    model_cfg: ModelConfig,
    fold: WalkForwardFold,
    variant: str,
) -> pd.DataFrame | None:
    # TimeSeriesSplit needs strictly more train rows than splits; on the small
    # synthetic fixtures used in tests this can fail for early folds, so we log
    # and skip that fold/variant rather than crashing the whole run.
    if model_cfg.cv_splits >= len(train_df):
        logger.warning(
            "Skipping fold test_quarter=%s variant=%s: cv_splits=%d >= train rows=%d",
            fold.test_quarter,
            variant,
            model_cfg.cv_splits,
            len(train_df),
        )
        return None

    X_train, X_test, _ = fit_transform_train_test(train_df, test_df, feature_cols)
    y_train_direction = (train_df[TARGET_COL] > 0).astype(int).to_numpy()
    y_train_return = train_df[TARGET_COL].to_numpy()

    direction_model = _fit_with_grid_search(
        XGBClassifier(random_state=model_cfg.seed, eval_metric="logloss"),
        model_cfg.xgboost_param_grid,
        model_cfg.cv_splits,
        X_train,
        y_train_direction,
    )
    return_model = _fit_with_grid_search(
        Ridge(random_state=model_cfg.seed),
        model_cfg.ridge_param_grid,
        model_cfg.cv_splits,
        X_train,
        y_train_return,
    )

    return pd.DataFrame(
        {
            "ticker": test_df["ticker"].to_numpy(),
            "quarter": test_df["quarter"].to_numpy(),
            "fold_test_quarter": fold.test_quarter,
            "model_variant": variant,
            "y_true_direction": (test_df[TARGET_COL] > 0).astype(int).to_numpy(),
            "y_true_return": test_df[TARGET_COL].to_numpy(),
            "y_pred_direction_proba": direction_model.predict_proba(X_test)[:, 1],
            "y_pred_return": return_model.predict(X_test),
        }
    )


def train_final_augmented_model(
    dataset_df: pd.DataFrame, feature_cols: list[str], model_cfg: ModelConfig
) -> tuple[XGBClassifier, pd.DataFrame]:
    """Fit one augmented XGBoost direction classifier on the full dataset, for
    SHAP interpretability only (Phase 6) — NOT a performance estimate. The only
    valid performance metrics come from the walk-forward, out-of-sample
    predictions in `train_baseline_and_augmented`; fitting on the full sample
    here would leak train/test separation if used for evaluation.

    Returns the fitted model and the (unscaled) feature DataFrame it was fit
    on, ready to pass into `src.evaluation.shap_analysis.compute_shap_importance`.
    """
    X = dataset_df[feature_cols].reset_index(drop=True)
    y = (dataset_df[TARGET_COL] > 0).astype(int).to_numpy()
    model = _fit_with_grid_search(
        XGBClassifier(random_state=model_cfg.seed, eval_metric="logloss"),
        model_cfg.xgboost_param_grid,
        model_cfg.cv_splits,
        X.to_numpy(),
        y,
    )
    return model, X
