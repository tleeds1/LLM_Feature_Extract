"""Persist and reload per-run model predictions, versioned by run ID."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.io import read_parquet, write_parquet

PREDICTIONS_FILENAME = "predictions.parquet"


def save_predictions(predictions_df: pd.DataFrame, run_id: str, runs_dir: Path) -> Path:
    """Write predictions_df to `{runs_dir}/{run_id}/predictions/predictions.parquet`
    and return the path written to.
    """
    out_path = runs_dir / run_id / "predictions" / PREDICTIONS_FILENAME
    write_parquet(predictions_df, out_path)
    return out_path


def load_predictions(run_id: str, runs_dir: Path) -> pd.DataFrame:
    """Read back the predictions previously saved for `run_id` via `save_predictions`."""
    in_path = runs_dir / run_id / "predictions" / PREDICTIONS_FILENAME
    return read_parquet(in_path)
