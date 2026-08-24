"""Unit tests for feature_schema JSON parsing and the call_llm_extract
retry-on-malformed-output loop. No real Anthropic API calls — the client is
a fake object with a `.messages.create` method.
"""

from __future__ import annotations

from typing import Any

import pytest

from src.feature_extraction_llm.feature_schema import (
    LLMFeatureOutput,
    MalformedLLMOutputError,
    parse_llm_json,
)
from src.feature_extraction_llm.llm_client import call_llm_extract
from src.feature_extraction_llm.prompt_loader import PromptTemplate
from src.utils.config import LLMConfig

VALID_JSON = (
    '{"guidance_specificity": 4, "hedging_ratio": 0.3, "tone_score": 0.5, '
    '"topic_flags": {"macro_risk": true, "competitive_pressure": false, "cost_inflation": false}}'
)


def test_parse_valid_json():
    result = parse_llm_json(VALID_JSON)
    assert isinstance(result, LLMFeatureOutput)
    assert result.guidance_specificity == 4
    assert result.topic_flags.macro_risk is True


def test_parse_json_wrapped_in_json_fence():
    result = parse_llm_json(f"```json\n{VALID_JSON}\n```")
    assert result.hedging_ratio == 0.3


def test_parse_json_wrapped_in_plain_fence():
    result = parse_llm_json(f"```\n{VALID_JSON}\n```")
    assert result.tone_score == 0.5


def test_parse_out_of_range_value_raises():
    invalid = VALID_JSON.replace('"guidance_specificity": 4', '"guidance_specificity": 7')
    with pytest.raises(MalformedLLMOutputError):
        parse_llm_json(invalid)


def test_parse_truncated_json_raises():
    truncated = VALID_JSON[:-5]
    with pytest.raises(MalformedLLMOutputError):
        parse_llm_json(truncated)


class _FakeTextBlock:
    def __init__(self, text: str):
        self.text = text


class _FakeResponse:
    def __init__(self, text: str):
        self.content = [_FakeTextBlock(text)]


class _FakeMessages:
    """Records call count and returns one canned response text per call."""

    def __init__(self, responses: list[str]):
        self._responses = responses
        self.call_count = 0

    def create(self, **kwargs: Any) -> _FakeResponse:
        text = self._responses[self.call_count]
        self.call_count += 1
        return _FakeResponse(text)


class _FakeClient:
    def __init__(self, responses: list[str]):
        self.messages = _FakeMessages(responses)


def _make_llm_config(max_retries: int) -> LLMConfig:
    return LLMConfig(
        provider="anthropic",
        provider_model="claude-sonnet-5",
        temperature=0.2,
        self_consistency_n=3,
        prompt_version="v1",
        max_retries=max_retries,
        backoff_base_seconds=0.01,
        max_output_tokens=512,
        anthropic_pricing={
            "cost_per_1k_input_tokens_usd": 0.003,
            "cost_per_1k_output_tokens_usd": 0.015,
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


def test_call_llm_extract_retries_and_succeeds_on_malformed_then_valid():
    client = _FakeClient(responses=["not json", VALID_JSON])

    result = call_llm_extract(
        section_text="text",
        section_name="prepared_remarks",
        ticker="ACME",
        quarter="2026Q2",
        prompt=_make_prompt(),
        llm_config=_make_llm_config(max_retries=3),
        client=client,
    )

    assert isinstance(result, LLMFeatureOutput)
    assert client.messages.call_count == 2


def test_call_llm_extract_raises_after_exhausting_retries():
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
        )

    assert client.messages.call_count == 3
