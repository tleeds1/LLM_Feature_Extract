"""Phase 3 CLI: build price-based baseline features + forward-return labels for
every ticker-quarter earnings event, cross-sectionally normalized, and persist.

Usage: python scripts/run_phase3_price_features.py [--config config/config.yaml]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from src.data_collection.price_loader import load_price_history  # noqa: E402
from src.feature_engineering_price.feature_builder import (  # noqa: E402
    baseline_feature_columns,
    build_price_feature_row,
)
from src.feature_engineering_price.normalization import cross_sectional_zscore  # noqa: E402
from src.utils.config import AppConfig, load_config  # noqa: E402
from src.utils.io import read_parquet, write_parquet  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402
from src.utils.run_tracker import generate_run_id, save_run_config  # noqa: E402

logger = get_logger(__name__)


def _build_all_feature_rows(cfg: AppConfig, earnings_calendar: pd.DataFrame) -> pd.DataFrame:
    rows = []
    price_history_cache: dict[str, pd.DataFrame] = {}
    for _, earnings_row in earnings_calendar.iterrows():
        ticker = earnings_row["ticker"]
        if ticker not in price_history_cache:
            price_history_cache[ticker] = load_price_history(ticker, cfg.paths.raw_dir)
        rows.append(
            build_price_feature_row(price_history_cache[ticker], earnings_row, cfg.features_price)
        )
    return pd.DataFrame(rows)


def _apply_cross_sectional_normalization(
    feature_df: pd.DataFrame, feature_cols: list[str]
) -> pd.DataFrame:
    """Normalize each feature column in place, grouped by event_date, so a
    stock's feature value is expressed relative to the other tickers reporting
    the same day (implementation_guideline.md Phase 3: "tránh scale bias giữa
    các cổ phiếu"). Labels (fwd_return_*) are deliberately excluded from
    feature_cols — they are the prediction target, not an input feature, and
    normalizing them would distort the metric ultimately evaluated against.
    """
    normalized = feature_df.copy()
    for col in feature_cols:
        normalized[col] = cross_sectional_zscore(normalized, col, group_col="event_date")
    return normalized


def _log_feature_coverage(feature_df: pd.DataFrame, feature_cols: list[str]) -> None:
    nan_counts = feature_df[feature_cols].isna().sum()
    logger.info(
        f"Price feature table: {len(feature_df)} rows. NaN counts per column:\n{nan_counts}"
    )


def run_phase3(cfg: AppConfig) -> str:
    run_id = generate_run_id("phase3")
    earnings_calendar = read_parquet(Path(cfg.paths.raw_dir) / "earnings_calendar.parquet")
    feature_cols = baseline_feature_columns(cfg.features_price)

    feature_df = _build_all_feature_rows(cfg, earnings_calendar)
    feature_df = _apply_cross_sectional_normalization(feature_df, feature_cols)
    _log_feature_coverage(feature_df, feature_cols)

    out_path = Path(cfg.paths.processed_dir) / "price_features.parquet"
    write_parquet(feature_df, out_path)
    save_run_config(run_id, cfg, cfg.paths.runs_dir, extra={"num_events": len(feature_df)})
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_id = run_phase3(cfg)
    logger.info(f"Phase 3 complete: {run_id}")


if __name__ == "__main__":
    main()
