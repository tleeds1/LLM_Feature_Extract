"""Unit tests for run_phase6_evaluate's Tier-2 additions: net-of-cost Sharpe
and the bootstrap SE / minimum-detectable-effect fields, covering the two
real gaps found by inspection: a frictionless-only backtest, and a bare
"not significant" verdict with no sense of how sensitive the test was.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.run_phase6_evaluate import _bootstrap_summary, _variant_metrics


def _build_predictions_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n_per_quarter = 10
    rows = []
    for quarter in ("2024Q1", "2024Q2", "2024Q3"):
        y_true = rng.normal(size=n_per_quarter)
        for variant, noise_scale in (("baseline", 1.0), ("augmented", 0.5)):
            y_pred = y_true + rng.normal(scale=noise_scale, size=n_per_quarter)
            for i in range(n_per_quarter):
                rows.append(
                    {
                        "ticker": f"T{i}",
                        "quarter": quarter,
                        "model_variant": variant,
                        "y_true_direction": int(y_true[i] > 0),
                        "y_true_return": y_true[i],
                        "y_pred_direction_proba": 0.5 + 0.1 * np.sign(y_pred[i]),
                        "y_pred_return": y_pred[i],
                    }
                )
    return pd.DataFrame(rows)


def test_variant_metrics_net_sharpe_equals_gross_at_zero_cost():
    predictions_df = _build_predictions_df()

    metrics = _variant_metrics(predictions_df, "baseline", quintile=0.2, cost_bps=0.0)

    assert metrics["long_short_sharpe_net"] == pytest.approx(metrics["long_short_sharpe_gross"])


def test_variant_metrics_net_sharpe_is_strictly_lower_with_positive_cost():
    predictions_df = _build_predictions_df()

    metrics = _variant_metrics(predictions_df, "baseline", quintile=0.2, cost_bps=10.0)

    assert metrics["long_short_sharpe_net"] < metrics["long_short_sharpe_gross"]


def test_bootstrap_summary_includes_finite_se_and_mde():
    predictions_df = _build_predictions_df()
    baseline = predictions_df.loc[predictions_df["model_variant"] == "baseline"]
    augmented = predictions_df.loc[predictions_df["model_variant"] == "augmented"]
    paired_df = baseline.merge(
        augmented, on=["ticker", "quarter"], suffixes=("_baseline", "_augmented")
    )

    summary = _bootstrap_summary(paired_df, iterations=200, seed=42, power_target=0.80)

    assert np.isfinite(summary["bootstrap_se"])
    assert summary["bootstrap_se"] >= 0
    assert np.isfinite(summary["minimum_detectable_effect"])
    assert summary["minimum_detectable_effect"] >= 0


def test_bootstrap_summary_mde_scales_with_power_target():
    # Requiring higher power for the same data must demand detecting a
    # larger effect, never a smaller one.
    predictions_df = _build_predictions_df()
    baseline = predictions_df.loc[predictions_df["model_variant"] == "baseline"]
    augmented = predictions_df.loc[predictions_df["model_variant"] == "augmented"]
    paired_df = baseline.merge(
        augmented, on=["ticker", "quarter"], suffixes=("_baseline", "_augmented")
    )

    low_power = _bootstrap_summary(paired_df, iterations=200, seed=42, power_target=0.60)
    high_power = _bootstrap_summary(paired_df, iterations=200, seed=42, power_target=0.95)

    assert high_power["minimum_detectable_effect"] > low_power["minimum_detectable_effect"]
