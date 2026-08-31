"""Unit tests for the Gemini REST call_llm_extract: the retry-on-malformed-
output loop, its interaction with RateLimiter, and the HTTP-layer behavior
(retry on 429/5xx, fail-fast on other 4xx, model fallback on 404). No real
network calls — urlrequest.urlopen is monkeypatched.
"""

from __future__ import annotations

import io
import json
from urllib import error as urlerror

import pytest

from src.feature_extraction_llm.feature_schema import LLMFeatureOutput, MalformedLLMOutputError
from src.feature_extraction_llm.gemini_client import (
    GeminiRestClient,
    _thinking_config_for_model,
    call_llm_extract,
)
from src.feature_extraction_llm.prompt_loader import PromptTemplate
from src.utils.config import LLMConfig
from src.utils.rate_limiter import RateLimiter

VALID_JSON = (
    '{"guidance_specificity": 4, "hedging_ratio": 0.3, "tone_score": 0.5, '
    '"topic_flags": {"macro_risk": true, "competitive_pressure": false, "cost_inflation": false}}'
)


def _gemini_response(text: str, prompt_tokens: int = 300, completion_tokens: int = 200) -> bytes:
    payload = {
        "candidates": [{"content": {"parts": [{"text": text}]}}],
        "usageMetadata": {
            "promptTokenCount": prompt_tokens,
            "candidatesTokenCount": completion_tokens,
        },
    }
    return json.dumps(payload).encode("utf-8")


def _blocked_response() -> bytes:
    return json.dumps({"promptFeedback": {"blockReason": "SAFETY"}}).encode("utf-8")


class _FakeHTTPResponse:
    def __init__(self, body: bytes):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> bool:
        return False


def _http_error(code: int, body: bytes = b'{"error": {"message": "boom"}}') -> urlerror.HTTPError:
    return urlerror.HTTPError(
        url="https://example.test", code=code, msg="error", hdrs=None, fp=io.BytesIO(body)
    )


class _FakeUrlopen:
    """Records the model requested on each call and returns/raises the next
    scripted outcome (a bytes body or an exception instance) in sequence.
    """

    def __init__(self, outcomes: list[bytes | Exception]):
        self._outcomes = outcomes
        self.call_count = 0
        self.requested_models: list[str] = []
        self.requested_payloads: list[dict] = []

    def __call__(self, request, timeout: float = 0) -> _FakeHTTPResponse:
        self.requested_models.append(request.full_url.split("/models/")[1].split(":")[0])
        self.requested_payloads.append(json.loads(request.data.decode("utf-8")))
        outcome = self._outcomes[self.call_count]
        self.call_count += 1
        if isinstance(outcome, Exception):
            raise outcome
        return _FakeHTTPResponse(outcome)


def _make_llm_config(max_retries: int, provider_model: str = "gemini-3.7-flash") -> LLMConfig:
    return LLMConfig(
        provider="gemini",
        provider_model=provider_model,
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


def _extract(monkeypatch, outcomes, tmp_path, max_retries=3, rate_limiter=None):
    fake_urlopen = _FakeUrlopen(outcomes)
    monkeypatch.setattr("src.feature_extraction_llm.gemini_client.urlrequest.urlopen", fake_urlopen)
    result = call_llm_extract(
        section_text="text",
        section_name="prepared_remarks",
        ticker="ACME",
        quarter="2026Q2",
        prompt=_make_prompt(),
        llm_config=_make_llm_config(max_retries=max_retries),
        client=GeminiRestClient(api_key="test-key"),
        rate_limiter=rate_limiter or _make_permissive_rate_limiter(tmp_path),
    )
    return result, fake_urlopen


def test_call_llm_extract_retries_and_succeeds_on_malformed_then_valid(monkeypatch, tmp_path):
    outcomes = [_gemini_response("not json"), _gemini_response(VALID_JSON)]
    result, fake_urlopen = _extract(monkeypatch, outcomes, tmp_path)

    assert isinstance(result, LLMFeatureOutput)
    assert fake_urlopen.call_count == 2


def test_call_llm_extract_raises_after_exhausting_retries(monkeypatch, tmp_path):
    outcomes = [_gemini_response("not json")] * 10

    with pytest.raises(MalformedLLMOutputError):
        _extract(monkeypatch, outcomes, tmp_path, max_retries=2)


def test_call_llm_extract_records_usage_against_rate_limiter(monkeypatch, tmp_path):
    rate_limiter = _make_permissive_rate_limiter(tmp_path)
    _extract(
        monkeypatch,
        [_gemini_response(VALID_JSON)],
        tmp_path,
        max_retries=1,
        rate_limiter=rate_limiter,
    )

    assert rate_limiter.requests_today == 1


def test_call_llm_extract_raises_daily_quota_exhausted(monkeypatch, tmp_path):
    from src.utils.rate_limiter import DailyQuotaExhaustedError

    exhausted_limiter = RateLimiter(
        requests_per_minute=1000,
        tokens_per_minute=10_000_000,
        requests_per_day=0,
        state_path=tmp_path / "rate_limit_state.json",
    )

    with pytest.raises(DailyQuotaExhaustedError):
        _extract(
            monkeypatch,
            [_gemini_response(VALID_JSON)],
            tmp_path,
            max_retries=1,
            rate_limiter=exhausted_limiter,
        )


def test_blocked_prompt_is_treated_as_malformed_and_retried(monkeypatch, tmp_path):
    outcomes = [_blocked_response(), _gemini_response(VALID_JSON)]
    result, fake_urlopen = _extract(monkeypatch, outcomes, tmp_path)

    assert isinstance(result, LLMFeatureOutput)
    assert fake_urlopen.call_count == 2


def test_retries_on_429_then_succeeds(monkeypatch, tmp_path):
    outcomes = [_http_error(429), _gemini_response(VALID_JSON)]
    result, fake_urlopen = _extract(monkeypatch, outcomes, tmp_path)

    assert isinstance(result, LLMFeatureOutput)
    assert fake_urlopen.call_count == 2


def test_fails_immediately_on_non_retryable_4xx(monkeypatch, tmp_path, caplog):
    outcomes = [_http_error(400, body=b'{"error": {"message": "bad request detail"}}')] * 5

    with pytest.raises(urlerror.HTTPError) as exc_info:
        _extract(monkeypatch, outcomes, tmp_path, max_retries=3)

    assert exc_info.value.code == 400
    assert "bad request detail" in caplog.text


def test_falls_back_to_next_model_on_404(monkeypatch, tmp_path):
    outcomes = [_http_error(404), _gemini_response(VALID_JSON)]
    result, fake_urlopen = _extract(monkeypatch, outcomes, tmp_path, max_retries=3)

    assert isinstance(result, LLMFeatureOutput)
    assert fake_urlopen.requested_models == ["gemini-3.7-flash", "gemini-2.5-flash"]


def test_thinking_config_uses_thinking_level_for_gemini_3():
    assert _thinking_config_for_model("gemini-3.7-flash") == {"thinkingLevel": "LOW"}


def test_thinking_config_uses_thinking_budget_for_gemini_2_5():
    assert _thinking_config_for_model("gemini-2.5-flash") == {"thinkingBudget": 0}


def test_request_payload_minimizes_thinking_for_configured_model(monkeypatch, tmp_path):
    _, fake_urlopen = _extract(monkeypatch, [_gemini_response(VALID_JSON)], tmp_path)

    generation_config = fake_urlopen.requested_payloads[0]["generationConfig"]
    assert generation_config["thinkingConfig"] == {"thinkingLevel": "LOW"}
