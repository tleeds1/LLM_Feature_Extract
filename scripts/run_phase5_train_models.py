"""Phase 5 CLI: build the merged model dataset, generate walk-forward folds,
and train baseline vs augmented models. Refuses to train on a sample smaller
than config.evaluation.min_events_warning_threshold unless --force is passed.

Usage: python scripts/run_phase5_train_models.py [--config config/config.yaml] [--force]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402

from src.feature_engineering_price.feature_builder import baseline_feature_columns  # noqa: E402
from src.models.dataset_builder import build_model_dataset  # noqa: E402
from src.models.predict_store import save_predictions  # noqa: E402
from src.models.train import train_baseline_and_augmented, train_final_augmented_model  # noqa: E402
from src.models.walk_forward import generate_walk_forward_folds, quarter_sort_key  # noqa: E402
from src.utils.config import AppConfig, load_config  # noqa: E402
from src.utils.io import read_parquet  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402
from src.utils.run_tracker import generate_run_id, save_run_config  # noqa: E402

logger = get_logger(__name__)


def _llm_feature_columns(llm_features_path: Path) -> list[str]:
    llm_df = read_parquet(llm_features_path)
    return [col for col in llm_df.columns if col not in ("ticker", "quarter")]


def _require_sufficient_events(num_events: int, threshold: int, force: bool) -> None:
    if num_events >= threshold or force:
        return
    raise SystemExit(
        f"Only {num_events} events available, below the configured warning threshold "
        f"of {threshold}. Training on this sample would not be statistically meaningful. "
        f"Pass --force to proceed anyway."
    )


def _save_shap_model(cfg: AppConfig, run_id: str, dataset_df, feature_cols: list[str]) -> None:
    """Persist a full-sample-fit augmented model + its feature columns for Phase 6's
    SHAP analysis (see train_final_augmented_model's docstring for why this is
    fit separately from the walk-forward evaluation models).
    """
    model, X = train_final_augmented_model(dataset_df, feature_cols, cfg.model)
    model_dir = Path(cfg.paths.runs_dir) / run_id / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "augmented_full_fit.joblib")
    (model_dir / "augmented_feature_columns.json").write_text(
        json.dumps(list(X.columns)), encoding="utf-8"
    )


def run_phase5(cfg: AppConfig, force: bool) -> str:
    run_id = generate_run_id("phase5")
    price_features_path = Path(cfg.paths.processed_dir) / "price_features.parquet"
    llm_features_path = Path(cfg.paths.processed_dir) / "llm_features.parquet"

    dataset_df = build_model_dataset(price_features_path, llm_features_path)
    _require_sufficient_events(len(dataset_df), cfg.evaluation.min_events_warning_threshold, force)

    baseline_cols = baseline_feature_columns(cfg.features_price)
    llm_cols = _llm_feature_columns(llm_features_path)

    quarters = sorted(dataset_df["quarter"].unique(), key=quarter_sort_key)
    folds = generate_walk_forward_folds(quarters, cfg.model.min_train_quarters)
    if not folds:
        raise SystemExit(
            f"Not enough quarters ({len(quarters)}) for min_train_quarters="
            f"{cfg.model.min_train_quarters}; cannot build any walk-forward fold."
        )

    predictions_df = train_baseline_and_augmented(
        dataset_df, folds, baseline_cols, llm_cols, cfg.model
    )
    save_predictions(predictions_df, run_id, cfg.paths.runs_dir)
    _save_shap_model(cfg, run_id, dataset_df, baseline_cols + llm_cols)

    save_run_config(
        run_id,
        cfg,
        cfg.paths.runs_dir,
        extra={"num_events": len(dataset_df), "num_folds": len(folds)},
    )
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--force", action="store_true", help="Train even on a too-small sample")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_id = run_phase5(cfg, force=args.force)
    logger.info(f"Phase 5 complete: {run_id}")


if __name__ == "__main__":
    main()
