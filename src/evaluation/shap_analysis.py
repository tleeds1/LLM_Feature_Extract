"""SHAP-based feature importance for the augmented XGBoost model."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pandas as pd
import shap
import shap.explainers._tree as shap_tree_module


def _lenient_float(value: object) -> float:
    """Parse xgboost>=3.1's list-formatted base_score string (e.g.
    "[5.2E-1]") the same way shap>=0.50 does natively; falls through to the
    real float() for every other value shap._tree parses.
    """
    if isinstance(value, str) and value.startswith("["):
        return float(value.strip("[]").split(",")[0])
    return float(value)


@contextmanager
def _lenient_float_parsing() -> Iterator[None]:
    """Work around shap<0.50's TreeExplainer crashing on xgboost>=3.1 models:
    xgboost>=3.1 serializes base_score as "[value]" instead of a plain float
    string, and shap.explainers._tree does a bare float(...) on it (raising
    ValueError). shap>=0.50 fixes this natively (see
    https://github.com/shap/shap/pull/4187), but that release requires
    Python>=3.11. Shadows the builtin `float` name in shap's `_tree` module
    only for the duration of this context — `_tree.py` resolves the bare
    name `float` from its own module globals first, so this intercepts
    exactly the calls that need it without touching the real builtin.
    """
    shap_tree_module.float = _lenient_float
    try:
        yield
    finally:
        del shap_tree_module.float


def compute_shap_importance(fitted_xgb_model, X: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute SHAP value per feature, sorted descending.

    Used to check which LLM-derived features drive the augmented model's
    predictions, so the contribution can be sanity-checked against economic
    intuition rather than accepted purely because the metric improved.

    Returns a DataFrame with columns `feature, mean_abs_shap`.
    """
    with _lenient_float_parsing():
        explainer = shap.TreeExplainer(fitted_xgb_model)
    shap_values = explainer.shap_values(X)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance = pd.DataFrame({"feature": X.columns, "mean_abs_shap": mean_abs_shap})
    return importance.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
