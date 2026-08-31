"""Phase 6 CLI: evaluate a Phase 5 run's predictions — IC/AUC/Sharpe per
variant, bootstrap CI on Delta IC, SHAP feature importance, and a robustness
check excluding outlier events. Writes a JSON summary to the run directory.

Usage: python scripts/run_phase6_evaluate.py --phase5-run-id <run_id> [--config config/config.yaml]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402

from src.evaluation.bootstrap import bootstrap_delta_ic_ci  # noqa: E402
from src.evaluation.metrics import (  # noqa: E402
    compute_auc,
    cross_sectional_information_coefficient,
    delta_ic,
    long_short_quintile_sharpe,
)
from src.evaluation.power import minimum_detectable_effect  # noqa: E402
from src.evaluation.robustness import exclude_outlier_events  # noqa: E402
from src.evaluation.shap_analysis import compute_shap_importance  # noqa: E402
from src.models.dataset_builder import build_model_dataset  # noqa: E402
from src.models.predict_store import load_predictions  # noqa: E402
from src.utils.config import AppConfig, load_config  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402
from src.utils.run_tracker import generate_run_id, save_run_config  # noqa: E402

logger = get_logger(__name__)


def _variant_metrics(
    predictions_df: pd.DataFrame, variant: str, quintile: float, cost_bps: float
) -> dict:
    rows = predictions_df.loc[predictions_df["model_variant"] == variant]
    pred, true_return = rows["y_pred_return"].to_numpy(), rows["y_true_return"].to_numpy()
    return {
        "ic": cross_sectional_information_coefficient(
            pred, true_return, rows["quarter"].to_numpy()
        ),
        "auc": compute_auc(
            rows["y_pred_direction_proba"].to_numpy(), rows["y_true_direction"].to_numpy()
        ),
        "long_short_sharpe_gross": long_short_quintile_sharpe(pred, true_return, quintile),
        "long_short_sharpe_net": long_short_quintile_sharpe(
            pred, true_return, quintile, cost_bps=cost_bps
        ),
    }


def _paired_baseline_augmented(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Align baseline/augmented predictions for the same (ticker, quarter) event
    into one row, required for delta-IC bootstrap and robustness filtering.
    """
    baseline = predictions_df.loc[predictions_df["model_variant"] == "baseline"]
    augmented = predictions_df.loc[predictions_df["model_variant"] == "augmented"]
    return baseline.merge(augmented, on=["ticker", "quarter"], suffixes=("_baseline", "_augmented"))


def _bootstrap_summary(
    paired_df: pd.DataFrame, iterations: int, seed: int, power_target: float
) -> dict:
    point, lower, upper, se = bootstrap_delta_ic_ci(
        paired_df["y_pred_return_baseline"].to_numpy(),
        paired_df["y_pred_return_augmented"].to_numpy(),
        paired_df["y_true_return_baseline"].to_numpy(),
        paired_df["quarter"].to_numpy(),
        n_iterations=iterations,
        seed=seed,
    )
    return {
        "point_estimate": point,
        "ci_lower": lower,
        "ci_upper": upper,
        "significant": bool(lower > 0 or upper < 0),
        "bootstrap_se": se,
        "minimum_detectable_effect": minimum_detectable_effect(se, power=power_target),
    }


def _shap_summary(cfg: AppConfig, phase5_run_id: str) -> list[dict] | None:
    model_dir = Path(cfg.paths.runs_dir) / phase5_run_id / "models"
    model_path = model_dir / "augmented_full_fit.joblib"
    columns_path = model_dir / "augmented_feature_columns.json"
    if not model_path.exists() or not columns_path.exists():
        logger.warning(f"No persisted SHAP model found at {model_dir}; skipping SHAP analysis")
        return None

    model, dataset_df, feature_cols = _reload_shap_inputs(cfg, model_path, columns_path)
    importance_df = compute_shap_importance(model, dataset_df[feature_cols])
    return importance_df.to_dict(orient="records")


def _reload_shap_inputs(cfg: AppConfig, model_path: Path, columns_path: Path):
    model = joblib.load(model_path)
    feature_cols = json.loads(columns_path.read_text(encoding="utf-8"))
    dataset_df = build_model_dataset(
        Path(cfg.paths.processed_dir) / "price_features.parquet",
        Path(cfg.paths.processed_dir) / "llm_features.parquet",
    )
    return model, dataset_df, feature_cols


def run_phase6(cfg: AppConfig, phase5_run_id: str) -> str:
    run_id = generate_run_id("phase6")
    predictions_df = load_predictions(phase5_run_id, cfg.paths.runs_dir)

    baseline_metrics = _variant_metrics(
        predictions_df,
        "baseline",
        cfg.evaluation.long_short_quintile,
        cfg.evaluation.transaction_cost_bps,
    )
    augmented_metrics = _variant_metrics(
        predictions_df,
        "augmented",
        cfg.evaluation.long_short_quintile,
        cfg.evaluation.transaction_cost_bps,
    )
    paired_df = _paired_baseline_augmented(predictions_df)

    bootstrap_summary = _bootstrap_summary(
        paired_df,
        cfg.evaluation.bootstrap_iterations,
        cfg.model.seed,
        cfg.evaluation.power_target,
    )
    robust_paired_df = exclude_outlier_events(
        paired_df, "y_true_return_baseline", cfg.evaluation.outlier_std_threshold
    )
    robustness_summary = _bootstrap_summary(
        robust_paired_df,
        cfg.evaluation.bootstrap_iterations,
        cfg.model.seed,
        cfg.evaluation.power_target,
    )

    summary = {
        "phase5_run_id": phase5_run_id,
        "baseline": baseline_metrics,
        "augmented": augmented_metrics,
        "delta_ic": delta_ic(augmented_metrics["ic"], baseline_metrics["ic"]),
        "bootstrap_delta_ic": bootstrap_summary,
        "robustness_bootstrap_delta_ic": robustness_summary,
        "num_events_excluded_as_outliers": len(paired_df) - len(robust_paired_df),
        "shap_importance": _shap_summary(cfg, phase5_run_id),
    }

    summary_path = Path(cfg.paths.runs_dir) / run_id / "evaluation_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_json = json.dumps(summary, indent=2, default=float)
    summary_path.write_text(summary_json, encoding="utf-8")
    logger.info(f"Phase 6 summary written to {summary_path}:\n{summary_json}")

    save_run_config(run_id, cfg, cfg.paths.runs_dir, extra={"phase5_run_id": phase5_run_id})
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--phase5-run-id", required=True, help="run_id produced by Phase 5")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_id = run_phase6(cfg, args.phase5_run_id)
    logger.info(f"Phase 6 complete: {run_id}")


if __name__ == "__main__":
    main()
