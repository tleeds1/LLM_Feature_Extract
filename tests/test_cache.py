"""Unit tests for src/feature_extraction_llm/cache.py — round-trip save/load
and cache-hit avoidance of a second (would-be-paid) extraction call."""

from __future__ import annotations

from pathlib import Path

from src.feature_extraction_llm.cache import (
    build_cache_key,
    load_cached_result,
    save_cached_result,
)


def test_cache_round_trip(tmp_path: Path):
    key = build_cache_key("ACME", "2026Q2", "prepared_remarks", "v1")
    payload = {"guidance_specificity": 4, "hedging_ratio": 0.3}

    assert load_cached_result(key, tmp_path) is None

    save_cached_result(key, tmp_path, payload)

    assert load_cached_result(key, tmp_path) == payload


def test_cache_hit_avoids_second_call(tmp_path: Path):
    key = build_cache_key("ACME", "2026Q2", "qa_section", "v1")
    payload = {"tone_score": 0.5}
    save_cached_result(key, tmp_path, payload)

    call_count = 0

    def fake_extract_fn() -> dict:
        nonlocal call_count
        call_count += 1
        return payload

    cached = load_cached_result(key, tmp_path)
    result = cached if cached is not None else fake_extract_fn()

    assert result == payload
    assert call_count == 0
