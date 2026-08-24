"""Unit tests for the Gemini call_llm_extract retry-on-malformed-output loop
and its interaction with RateLimiter. No real Gemini API calls — the client
is a fake object with a `.models.generate_content` method.
"""

from __future__ import annotations

from typing import Any

import pytest

from src.feature_extraction_llm.feature_schema import LLMFeatureOutput, MalformedLLMOutputError
from src.feature_extraction_llm.gemini_client import call_llm_extract
from src.feature_extraction_llm.prompt_loader import PromptTemplate
from src.utils.config import LLMConfig
from src.utils.rate_limiter import RateLimiter

VALID_JSON = (
    '{"guidance_specificity": 4, "hedging_ratio": 0.3, "tone_score": 0.5, '
    '"topic_flags": {"macro_risk": true, "competitive_pressure": false, "cost_inflation": false}}'
)


class _FakeUsageMetadata:
    def __init__(self, total_token_count: int):
        self.total_token_count = total_token_count


class _FakeResponse:
    def __init__(self, text: str, total_token_count: int = 500):
        self.text = text
        self.usage_metadata = _FakeUsageMetadata(total_token_count)


class _FakeModels:
    """Records call count and returns one canned response text per call."""

    def __init__(self, responses: list[str]):
        self._responses = responses
        self.call_count = 0

    def generate_content(self, **kwargs: Any) -> _FakeResponse:
        text = self._responses[self.call_count]
        self.call_count += 1
        return _FakeResponse(text)


class _FakeClient:
    def __init__(self, responses: list[str]):
        self.models = _FakeModels(responses)


def _make_llm_config(max_retries: int) -> LLMConfig:
    return LLMConfig(
        provider="gemini",
        provider_model="gemini-2.5-flash",
        tier="free",
        temperature=0.2,
        self_consistency_n=3,
        prompt_version="v1",
        max_retries=max_retries,
        backoff_base_seconds=0.01,
        max_output_tokens=512,
        gemini_free_tier={
            "requests_per_minute": 10,
            "tokens_per_minute": 250000,
            "requests_per_day": 250,
        },
        est_input_tokens_per_call=3000,
        est_output_tokens_per_call=200,
    )


def _make_prompt() -> PromptTemplate:
    return PromptTemplate(
        version="v1",
        system_prompt="system",
        user_prompt_template="Section: {section_name} {ticker} {quarter} {section_text}",
        retry_instruction="Please respond with valid JSON only.",
    )


def _make_permissive_rate_limiter(tmp_path) -> RateLimiter:
    """A RateLimiter with generous limits so tests never actually block."""
    return RateLimiter(
        requests_per_minute=1000,
        tokens_per_minute=10_000_000,
        requests_per_day=1000,
        state_path=tmp_path / "rate_limit_state.json",
    )


def test_call_llm_extract_retries_and_succeeds_on_malformed_then_valid(tmp_path):
    client = _FakeClient(responses=["not json", VALID_JSON])

    result = call_llm_extract(
        section_text="text",
        section_name="prepared_remarks",
        ticker="ACME",
        quarter="2026Q2",
        prompt=_make_prompt(),
        llm_config=_make_llm_config(max_retries=3),
        client=client,
        rate_limiter=_make_permissive_rate_limiter(tmp_path),
    )

    assert isinstance(result, LLMFeatureOutput)
    assert client.models.call_count == 2


def test_call_llm_extract_raises_after_exhausting_retries(tmp_path):
    client = _FakeClient(responses=["not json"] * 10)

    with pytest.raises(MalformedLLMOutputError):
        call_llm_extract(
            section_text="text",
            section_name="qa_section",
            ticker="ACME",
            quarter="2026Q2",
            prompt=_make_prompt(),
            llm_config=_make_llm_config(max_retries=2),
            client=client,
            rate_limiter=_make_permissive_rate_limiter(tmp_path),
        )

    assert client.models.call_count == 3


def test_call_llm_extract_records_usage_against_rate_limiter(tmp_path):
    client = _FakeClient(responses=[VALID_JSON])
    rate_limiter = _make_permissive_rate_limiter(tmp_path)

    call_llm_extract(
        section_text="text",
        section_name="prepared_remarks",
        ticker="ACME",
        quarter="2026Q2",
        prompt=_make_prompt(),
        llm_config=_make_llm_config(max_retries=1),
        client=client,
        rate_limiter=rate_limiter,
    )

    assert rate_limiter.requests_today == 1


def test_call_llm_extract_raises_daily_quota_exhausted(tmp_path):
    from src.utils.rate_limiter import DailyQuotaExhaustedError

    client = _FakeClient(responses=[VALID_JSON])
    exhausted_limiter = RateLimiter(
        requests_per_minute=1000,
        tokens_per_minute=10_000_000,
        requests_per_day=0,
        state_path=tmp_path / "rate_limit_state.json",
    )

    with pytest.raises(DailyQuotaExhaustedError):
        call_llm_extract(
            section_text="text",
            section_name="prepared_remarks",
            ticker="ACME",
            quarter="2026Q2",
            prompt=_make_prompt(),
            llm_config=_make_llm_config(max_retries=1),
            client=client,
            rate_limiter=exhausted_limiter,
        )
