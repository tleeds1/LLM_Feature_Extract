"""Unit tests for src/feature_extraction_llm/self_consistency.py aggregation
logic, using a fake extract_fn — no API calls."""

from __future__ import annotations

import statistics

import pytest

from src.feature_extraction_llm.feature_schema import LLMFeatureOutput, TopicFlags
from src.feature_extraction_llm.self_consistency import run_self_consistency


def _make_output(
    guidance: int, hedging: float, tone: float, macro: bool, competitive: bool, cost: bool
) -> LLMFeatureOutput:
    return LLMFeatureOutput(
        guidance_specificity=guidance,
        hedging_ratio=hedging,
        tone_score=tone,
        topic_flags=TopicFlags(
            macro_risk=macro, competitive_pressure=competitive, cost_inflation=cost
        ),
    )


def test_run_self_consistency_aggregates_mean_and_majority_vote():
    outputs = [
        _make_output(3, 0.2, 0.5, True, False, False),
        _make_output(4, 0.4, 0.7, True, False, True),
        _make_output(5, 0.6, 0.3, False, False, True),
    ]
    calls = iter(outputs)
    call_count = 0

    def fake_extract_fn() -> LLMFeatureOutput:
        nonlocal call_count
        call_count += 1
        return next(calls)

    aggregated, reliability = run_self_consistency(fake_extract_fn, n=3)

    assert call_count == 3
    assert aggregated.guidance_specificity == 4  # round(mean(3, 4, 5)) == 4
    assert aggregated.hedging_ratio == pytest.approx(0.4)
    assert aggregated.tone_score == pytest.approx(0.5)
    assert aggregated.topic_flags.macro_risk is True  # 2/3 true
    assert aggregated.topic_flags.competitive_pressure is False  # 0/3 true
    assert aggregated.topic_flags.cost_inflation is True  # 2/3 true

    assert reliability["hedging_ratio_stdev"] == pytest.approx(statistics.pstdev([0.2, 0.4, 0.6]))
    assert reliability["tone_score_stdev"] == pytest.approx(statistics.pstdev([0.5, 0.7, 0.3]))
    assert reliability["guidance_specificity_stdev"] == pytest.approx(statistics.pstdev([3, 4, 5]))
    assert reliability["macro_risk_disagreement"] == pytest.approx(1 / 3)
    assert reliability["competitive_pressure_disagreement"] == pytest.approx(0.0)
    assert reliability["cost_inflation_disagreement"] == pytest.approx(1 / 3)


def test_run_self_consistency_guidance_specificity_stays_integer():
    outputs = [
        _make_output(2, 0.1, -0.2, False, False, False),
        _make_output(2, 0.1, -0.2, False, False, False),
        _make_output(3, 0.1, -0.2, False, False, False),
    ]
    calls = iter(outputs)

    aggregated, _ = run_self_consistency(lambda: next(calls), n=3)

    assert isinstance(aggregated.guidance_specificity, int)
    assert aggregated.guidance_specificity == 2  # round(mean(2, 2, 3)) == 2
