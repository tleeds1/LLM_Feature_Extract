"""Unit tests for provider/tier-aware cost and free-tier pacing estimation."""

from __future__ import annotations

from src.utils.config import LLMConfig
from src.utils.cost_estimator import (
    estimate_free_tier_pacing,
    estimate_llm_batch_cost,
    requires_payment_confirmation,
    resolve_pricing_usd_per_1k,
)

_COMMON_FIELDS = {
    "temperature": 0.2,
    "self_consistency_n": 3,
    "prompt_version": "v1",
    "max_retries": 3,
    "backoff_base_seconds": 2.0,
    "max_output_tokens": 512,
    "est_input_tokens_per_call": 1000,
    "est_output_tokens_per_call": 100,
}


def _anthropic_config() -> LLMConfig:
    return LLMConfig(
        provider="anthropic",
        provider_model="claude-sonnet-5",
        anthropic_pricing={
            "cost_per_1k_input_tokens_usd": 0.003,
            "cost_per_1k_output_tokens_usd": 0.015,
        },
        **_COMMON_FIELDS,
    )


def _gemini_free_config() -> LLMConfig:
    return LLMConfig(
        provider="gemini",
        provider_model="gemini-2.5-flash",
        tier="free",
        gemini_free_tier={
            "requests_per_minute": 10,
            "tokens_per_minute": 250000,
            "requests_per_day": 250,
        },
        **_COMMON_FIELDS,
    )


def _gemini_paid_config() -> LLMConfig:
    return LLMConfig(
        provider="gemini",
        provider_model="gemini-2.5-flash",
        tier="paid",
        gemini_paid_tier={
            "requests_per_minute": 1000,
            "tokens_per_minute": 4_000_000,
            "requests_per_day": 50000,
            "cost_per_1k_input_tokens_usd": 0.0003,
            "cost_per_1k_output_tokens_usd": 0.0025,
        },
        **_COMMON_FIELDS,
    )


def test_anthropic_requires_payment_confirmation():
    assert requires_payment_confirmation(_anthropic_config()) is True


def test_gemini_free_tier_does_not_require_payment_confirmation():
    assert requires_payment_confirmation(_gemini_free_config()) is False


def test_gemini_paid_tier_requires_payment_confirmation():
    assert requires_payment_confirmation(_gemini_paid_config()) is True


def test_gemini_free_tier_pricing_is_zero():
    assert resolve_pricing_usd_per_1k(_gemini_free_config()) == (0.0, 0.0)


def test_anthropic_pricing_resolves_from_anthropic_block():
    assert resolve_pricing_usd_per_1k(_anthropic_config()) == (0.003, 0.015)


def test_gemini_paid_pricing_resolves_from_paid_block():
    assert resolve_pricing_usd_per_1k(_gemini_paid_config()) == (0.0003, 0.0025)


def test_estimate_llm_batch_cost_is_zero_on_free_tier():
    estimate = estimate_llm_batch_cost(10, _gemini_free_config())
    assert estimate.total_calls == 10 * 2 * 3
    assert estimate.estimated_usd == 0.0


def test_estimate_llm_batch_cost_matches_hand_computed_value_for_anthropic():
    estimate = estimate_llm_batch_cost(10, _anthropic_config())
    total_calls = 10 * 2 * 3
    expected = total_calls * 1000 / 1000 * 0.003 + total_calls * 100 / 1000 * 0.015
    assert estimate.total_calls == total_calls
    assert estimate.estimated_usd == expected


def test_free_tier_pacing_ceil_divides_across_days():
    pacing = estimate_free_tier_pacing(50, _gemini_free_config())
    total_calls = 50 * 2 * 3  # 300
    assert pacing.total_calls == total_calls
    assert pacing.requests_per_day == 250
    assert pacing.estimated_days == 2  # 300 / 250 -> ceil to 2
