"""SHAP-based feature importance for the augmented XGBoost model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap


def compute_shap_importance(fitted_xgb_model, X: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute SHAP value per feature, sorted descending.

    Used to check which LLM-derived features drive the augmented model's
    predictions, so the contribution can be sanity-checked against economic
    intuition rather than accepted purely because the metric improved.

    Returns a DataFrame with columns `feature, mean_abs_shap`.
    """
    explainer = shap.TreeExplainer(fitted_xgb_model)
    shap_values = explainer.shap_values(X)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance = pd.DataFrame({"feature": X.columns, "mean_abs_shap": mean_abs_shap})
    return importance.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
