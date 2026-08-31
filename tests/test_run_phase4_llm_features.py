"""Unit tests for run_phase4_llm_features._count_uncached_candidates, which
keeps the Phase 4 cost/pacing dry-run accurate on a re-run that mostly hits
the cache — see the docstring on the function itself for why this matters.
"""

from __future__ import annotations

from scripts.run_phase4_llm_features import _count_uncached_candidates
from src.feature_extraction_llm.cache import build_cache_key, save_cached_result

PROMPT_VERSION = "v1"


def _cache_section(ticker: str, quarter: str, section: str, cache_dir) -> None:
    key = build_cache_key(ticker, quarter, section, PROMPT_VERSION)
    save_cached_result(key, cache_dir, {"features": {}, "reliability": {}})


def test_fully_cached_candidate_is_not_counted(tmp_path):
    _cache_section("AAPL", "2024Q4", "prepared_remarks", tmp_path)
    _cache_section("AAPL", "2024Q4", "qa_section", tmp_path)

    count = _count_uncached_candidates([("AAPL", "2024Q4")], PROMPT_VERSION, tmp_path)

    assert count == 0


def test_partially_cached_candidate_is_counted(tmp_path):
    _cache_section("AAPL", "2024Q4", "prepared_remarks", tmp_path)
    # qa_section not cached.

    count = _count_uncached_candidates([("AAPL", "2024Q4")], PROMPT_VERSION, tmp_path)

    assert count == 1


def test_uncached_candidate_is_counted(tmp_path):
    count = _count_uncached_candidates([("AAPL", "2024Q4")], PROMPT_VERSION, tmp_path)

    assert count == 1


def test_mixed_batch_counts_only_uncached(tmp_path):
    _cache_section("AAPL", "2024Q4", "prepared_remarks", tmp_path)
    _cache_section("AAPL", "2024Q4", "qa_section", tmp_path)

    count = _count_uncached_candidates(
        [("AAPL", "2024Q4"), ("MSFT", "2024Q4")], PROMPT_VERSION, tmp_path
    )

    assert count == 1
