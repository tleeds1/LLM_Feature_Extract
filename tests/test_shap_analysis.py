"""Tests for src/evaluation/shap_analysis.py, focused on the base_score
workaround for shap<0.50 + xgboost>=3.1 (see shap_analysis._lenient_float)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.evaluation.shap_analysis import (
    _lenient_float,
    _lenient_float_parsing,
    compute_shap_importance,
)


def _fit_model(n_rows: int = 50, n_features: int = 3) -> tuple[XGBClassifier, pd.DataFrame]:
    rng = np.random.default_rng(seed=42)
    X = pd.DataFrame(
        rng.random((n_rows, n_features)), columns=[f"feature_{i}" for i in range(n_features)]
    )
    y = (rng.random(n_rows) > 0.5).astype(int)
    model = XGBClassifier(n_estimators=5, max_depth=2, random_state=42, eval_metric="logloss")
    model.fit(X, y)
    return model, X


def test_lenient_float_strips_brackets_from_list_valued_string():
    assert _lenient_float("[5.2E-1]") == 0.52


def test_lenient_float_passes_through_plain_values():
    assert _lenient_float("0.5") == 0.5
    assert _lenient_float(0.5) == 0.5


def test_lenient_float_parsing_shadows_only_within_the_context():
    import shap.explainers._tree as shap_tree_module

    assert not hasattr(shap_tree_module, "float")
    with _lenient_float_parsing():
        assert shap_tree_module.float is _lenient_float
    assert not hasattr(shap_tree_module, "float")


def test_compute_shap_importance_does_not_raise_on_xgboost_list_valued_base_score():
    model, X = _fit_model()

    importance = compute_shap_importance(model, X)

    assert list(importance.columns) == ["feature", "mean_abs_shap"]
    assert set(importance["feature"]) == set(X.columns)
    assert (importance["mean_abs_shap"] >= 0).all()
