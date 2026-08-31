from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.models.dataset_builder import LookaheadViolationError, build_model_dataset
from src.utils.io import write_parquet

LLM_SECTIONS = ["prepared_remarks", "qa_section"]
LLM_METRICS = [
    "guidance_specificity",
    "hedging_ratio",
    "tone_score",
    "topic_macro_risk",
    "topic_competitive_pressure",
    "topic_cost_inflation",
]


def _make_price_features(as_of_offset_days: int = -3) -> pd.DataFrame:
    announcement_dates = pd.to_datetime(["2024-01-10", "2024-04-10"])
    return pd.DataFrame(
        {
            "ticker": ["AAA", "AAA"],
            "quarter": ["2024Q1", "2024Q2"],
            "announcement_date": announcement_dates,
            "announcement_time": ["before_market_open", "after_market_close"],
            "event_date": announcement_dates,
            "as_of_date": announcement_dates + pd.Timedelta(days=as_of_offset_days),
            "momentum_5d": [0.01, 0.02],
            "momentum_20d": [0.03, 0.04],
            "momentum_60d": [0.05, 0.06],
            "realized_vol_20d": [0.1, 0.11],
            "eps_surprise": [0.02, -0.01],
            "volume_zscore": [0.5, -0.5],
            "fwd_return_1d": [0.001, -0.002],
            "fwd_return_5d": [0.01, -0.02],
        }
    )


def _make_llm_features() -> pd.DataFrame:
    row = {"ticker": ["AAA", "AAA"], "quarter": ["2024Q1", "2024Q2"]}
    for section in LLM_SECTIONS:
        for metric in LLM_METRICS:
            row[f"{section}_{metric}"] = [0.1, 0.2]
    return pd.DataFrame(row)


def test_build_model_dataset_merges_on_ticker_and_quarter(tmp_path: Path):
    price_path = tmp_path / "price_features.parquet"
    llm_path = tmp_path / "llm_features.parquet"
    write_parquet(_make_price_features(), price_path)
    write_parquet(_make_llm_features(), llm_path)

    merged = build_model_dataset(price_path, llm_path)

    assert len(merged) == 2
    assert "momentum_5d" in merged.columns
    assert "prepared_remarks_tone_score" in merged.columns


def test_build_model_dataset_inner_join_drops_unmatched_rows(tmp_path: Path):
    price_path = tmp_path / "price_features.parquet"
    llm_path = tmp_path / "llm_features.parquet"
    write_parquet(_make_price_features(), price_path)

    llm_df = _make_llm_features().iloc[[0]]
    write_parquet(llm_df, llm_path)

    merged = build_model_dataset(price_path, llm_path)

    assert len(merged) == 1
    assert merged.iloc[0]["quarter"] == "2024Q1"


def test_build_model_dataset_drops_rows_with_no_label_yet(tmp_path: Path):
    price_path = tmp_path / "price_features.parquet"
    llm_path = tmp_path / "llm_features.parquet"
    price_df = _make_price_features()
    price_df.loc[1, "fwd_return_5d"] = float("nan")
    write_parquet(price_df, price_path)
    write_parquet(_make_llm_features(), llm_path)

    merged = build_model_dataset(price_path, llm_path)

    assert len(merged) == 1
    assert merged.iloc[0]["quarter"] == "2024Q1"


def test_build_model_dataset_raises_on_lookahead_violation(tmp_path: Path):
    price_path = tmp_path / "price_features.parquet"
    llm_path = tmp_path / "llm_features.parquet"
    # as_of_date after announcement_date violates the no-look-ahead invariant.
    write_parquet(_make_price_features(as_of_offset_days=3), price_path)
    write_parquet(_make_llm_features(), llm_path)

    with pytest.raises(LookaheadViolationError):
        build_model_dataset(price_path, llm_path)
