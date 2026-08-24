"""Thin parquet read/write helpers so every module persists data the same way."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_parquet(df: pd.DataFrame, path: Path | str) -> None:
    """Write df to path, creating parent directories as needed."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)


def read_parquet(path: Path | str) -> pd.DataFrame:
    """Read a parquet file, raising FileNotFoundError with a clear message if missing."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Expected parquet file not found: {in_path}")
    return pd.read_parquet(in_path)
