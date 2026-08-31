"""Gemini REST client (plain urllib, no SDK) for LLM feature extraction,
mirroring llm_client.py's call_llm_extract contract so Phase 4 can switch
providers via config.llm.provider without touching self_consistency.py or
feature_schema.py.

Calls POST {api_base}/models/{model}:generateContent directly, per the
project's proven internal pattern (see gemini_api_usage.md). Three
independent controls apply to every call:
  - RateLimiter.acquire()/record() enforces the provider's RPM/TPM/RPD quota
    (see src/utils/rate_limiter.py) — required on Gemini's free tier, which
    is far tighter than Anthropic's.
  - Transient errors (429 rate limit, 5xx server) retry with exponential
    backoff; any other HTTP error (400 bad request, 401/403 invalid key,
    etc.) fails immediately rather than wasting the backoff delay on a
    permanent failure.
  - If the configured model 404s, falls back to the next candidate in
    _FALLBACK_MODELS — guards against a model ID being renamed/deprecated.
The content-format retry loop (malformed JSON) is a fourth, separate
concern, identical in spirit to llm_client.py's.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from urllib import error as urlerror
from urllib import request as urlrequest

from src.feature_extraction_llm.feature_schema import (
    LLMFeatureOutput,
    MalformedLLMOutputError,
    parse_llm_json,
)
from src.feature_extraction_llm.prompt_loader import PromptTemplate
from src.utils.config import LLMConfig
from src.utils.logging_setup import get_logger
from src.utils.rate_limiter import RateLimiter
from src.utils.retry import with_backoff

logger = get_logger(__name__)

DEFAULT_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
_FALLBACK_MODELS = ("gemini-2.5-flash", "gemini-flash-latest")
_REQUEST_TIMEOUT_SECONDS = 120


@dataclass(frozen=True)
class GeminiRestClient:
    api_key: str
    api_base: str = DEFAULT_GEMINI_API_BASE


class _RetryableGeminiError(Exception):
    """Wraps a transient Gemini HTTP error (429 rate limit or 5xx server
    error) so with_backoff retries it. Any other HTTPError is left
    unwrapped and propagates immediately — retrying a bad API key or a
    malformed request would just waste the backoff delay.
    """


def _model_fallback_candidates(primary_model: str) -> list[str]:
    return [primary_model] + [m for m in _FALLBACK_MODELS if m != primary_model]


def _thinking_config_for_model(model: str) -> dict:
    """Minimize "thinking" tokens for this extraction task (a bounded 1-5
    rating + a few floats/booleans — no multi-step reasoning needed). Thinking
    tokens are billed and counted against maxOutputTokens, so leaving the
    model's default (HIGH on Gemini 3) can silently truncate the JSON output
    before it completes. Gemini 3.x uses `thinkingLevel`; Gemini 2.5.x uses
    the older `thinkingBudget` (0 disables it) — the field name differs by
    model generation, hence the branch.

    "LOW" (not "MINIMAL") is used for Gemini 3: gemini-3.7-flash only
    accepts LOW/MEDIUM/HIGH and rejects MINIMAL with a 400 — LOW is the
    lowest level confirmed to work across the Gemini 3.x family.
    """
    if model.startswith("gemini-3"):
        return {"thinkingLevel": "LOW"}
    return {"thinkingBudget": 0}


def _post_generate_content(
    client: GeminiRestClient,
    model: str,
    system_prompt: str,
    user_message: str,
    llm_config: LLMConfig,
) -> dict:
    endpoint = f"{client.api_base}/models/{model}:generateContent"
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"parts": [{"text": user_message}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "temperature": llm_config.temperature,
            "maxOutputTokens": llm_config.max_output_tokens,
            "thinkingConfig": _thinking_config_for_model(model),
        },
    }
    request = urlrequest.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-goog-api-key": client.api_key},
        method="POST",
    )
    with urlrequest.urlopen(request, timeout=_REQUEST_TIMEOUT_SECONDS) as response:
        return json.loads(response.read().decode("utf-8"))


def _call_with_model_fallback(
    client: GeminiRestClient,
    model_candidates: list[str],
    system_prompt: str,
    user_message: str,
    llm_config: LLMConfig,
) -> dict:
    """Call the active (first) model candidate, falling back to the next one
    on a 404 (model not found/deprecated) and converting 429/5xx into
    _RetryableGeminiError. model_candidates is mutated in place so a fallback
    sticks across with_backoff's later retry attempts.
    """
    try:
        return _post_generate_content(
            client, model_candidates[0], system_prompt, user_message, llm_config
        )
    except urlerror.HTTPError as exc:
        if exc.code == 404 and len(model_candidates) > 1:
            failed_model = model_candidates.pop(0)
            logger.warning(
                f"Gemini model {failed_model!r} not found; falling back to "
                f"{model_candidates[0]!r}"
            )
            return _call_with_model_fallback(
                client, model_candidates, system_prompt, user_message, llm_config
            )
        if exc.code == 429 or exc.code >= 500:
            raise _RetryableGeminiError(str(exc)) from exc
        body = exc.read().decode("utf-8", errors="ignore")
        logger.error(
            f"Gemini request failed with HTTP {exc.code} for model "
            f"{model_candidates[0]!r}: {body}"
        )
        raise


def _extract_response_text(data: dict) -> str:
    block_reason = data.get("promptFeedback", {}).get("blockReason")
    if block_reason:
        raise MalformedLLMOutputError(f"Gemini blocked prompt: {block_reason}")
    parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    return "\n".join(part.get("text", "") for part in parts if part.get("text")).strip()


def _extract_token_usage(data: dict) -> int:
    usage = data.get("usageMetadata", {})
    prompt_tokens = int(usage.get("promptTokenCount", 0) or 0)
    completion_tokens = int(usage.get("candidatesTokenCount", 0) or 0)
    return prompt_tokens + completion_tokens


def _request_completion(
    client: GeminiRestClient,
    llm_config: LLMConfig,
    rate_limiter: RateLimiter,
    system_prompt: str,
    user_message: str,
) -> str:
    """Call Gemini's generateContent once (rate-limited + transport-retried)
    and return the response text.
    """
    estimated_tokens = llm_config.est_input_tokens_per_call + llm_config.est_output_tokens_per_call
    rate_limiter.acquire(estimated_tokens)

    model_candidates = _model_fallback_candidates(llm_config.provider_model)

    def _call() -> dict:
        return _call_with_model_fallback(
            client, model_candidates, system_prompt, user_message, llm_config
        )

    data = with_backoff(
        _call,
        max_retries=llm_config.max_retries,
        base_delay_seconds=llm_config.backoff_base_seconds,
        retry_on=(_RetryableGeminiError,),
        on_retry_context="gemini.generateContent",
    )
    text = _extract_response_text(data)
    actual_tokens = _extract_token_usage(data) or estimated_tokens
    rate_limiter.record(actual_tokens)
    return text


def call_llm_extract(
    section_text: str,
    section_name: str,
    ticker: str,
    quarter: str,
    prompt: PromptTemplate,
    llm_config: LLMConfig,
    client: GeminiRestClient,
    rate_limiter: RateLimiter,
) -> LLMFeatureOutput:
    """Extract structured features from one transcript section via Gemini.

    Same content-format retry behavior as llm_client.call_llm_extract: retries
    up to llm_config.max_retries times on malformed JSON (including a
    blocked-prompt response — see _extract_response_text), appending
    prompt.retry_instruction to the prompt, and raises MalformedLLMOutputError
    if still malformed after exhausting retries — never fabricates a fallback
    value (implementation_guideline.md risk #2).
    """
    user_message = prompt.user_prompt_template.format(
        section_name=section_name, ticker=ticker, quarter=quarter, section_text=section_text
    )
    last_error: MalformedLLMOutputError

    for attempt in range(llm_config.max_retries + 1):
        try:
            raw_text = _request_completion(
                client, llm_config, rate_limiter, prompt.system_prompt, user_message
            )
            return parse_llm_json(raw_text)
        except MalformedLLMOutputError as exc:
            logger.warning(
                f"Malformed Gemini output for {ticker} {quarter} {section_name} "
                f"(attempt {attempt + 1}/{llm_config.max_retries + 1}): {exc}"
            )
            last_error = exc
            user_message = f"{user_message}\n\n{prompt.retry_instruction}"

    raise last_error
