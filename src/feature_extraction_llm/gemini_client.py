"""Gemini (google-genai SDK) wrapper for LLM feature extraction, mirroring
llm_client.py's call_llm_extract contract so Phase 4 can switch providers via
config.llm.provider without touching self_consistency.py or feature_schema.py.

Two independent controls apply to every call:
  - RateLimiter.acquire()/record() enforces the provider's RPM/TPM/RPD quota
    (see src/utils/rate_limiter.py) — required on Gemini's free tier, which
    is far tighter than Anthropic's.
  - with_backoff retries transient transport/API failures on a single
    generate_content call, independent of the rate limiter.
The content-format retry loop (malformed JSON) is a third, separate concern,
identical in spirit to llm_client.py's.
"""

from __future__ import annotations

from typing import Any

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


def _request_completion(
    client: Any,
    llm_config: LLMConfig,
    rate_limiter: RateLimiter,
    system_prompt: str,
    user_message: str,
) -> str:
    """Call Gemini's generate_content once (rate-limited + transport-retried)
    and return the response text.
    """
    from google.genai import types

    estimated_tokens = llm_config.est_input_tokens_per_call + llm_config.est_output_tokens_per_call
    rate_limiter.acquire(estimated_tokens)

    def _call() -> Any:
        return client.models.generate_content(
            model=llm_config.provider_model,
            contents=user_message,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=llm_config.temperature,
                max_output_tokens=llm_config.max_output_tokens,
            ),
        )

    response = with_backoff(
        _call,
        max_retries=llm_config.max_retries,
        base_delay_seconds=llm_config.backoff_base_seconds,
        on_retry_context="gemini.models.generate_content",
    )
    actual_tokens = _extract_total_tokens(response) or estimated_tokens
    rate_limiter.record(actual_tokens)
    return response.text


def _extract_total_tokens(response: Any) -> int | None:
    usage = getattr(response, "usage_metadata", None)
    return getattr(usage, "total_token_count", None) if usage is not None else None


def call_llm_extract(
    section_text: str,
    section_name: str,
    ticker: str,
    quarter: str,
    prompt: PromptTemplate,
    llm_config: LLMConfig,
    client: Any,
    rate_limiter: RateLimiter,
) -> LLMFeatureOutput:
    """Extract structured features from one transcript section via Gemini.

    Same content-format retry behavior as llm_client.call_llm_extract: retries
    up to llm_config.max_retries times on malformed JSON, appending
    prompt.retry_instruction to the prompt, and raises MalformedLLMOutputError
    if still malformed after exhausting retries — never fabricates a fallback
    value (implementation_guideline.md risk #2).
    """
    user_message = prompt.user_prompt_template.format(
        section_name=section_name, ticker=ticker, quarter=quarter, section_text=section_text
    )
    last_error: MalformedLLMOutputError

    for attempt in range(llm_config.max_retries + 1):
        raw_text = _request_completion(
            client, llm_config, rate_limiter, prompt.system_prompt, user_message
        )
        try:
            return parse_llm_json(raw_text)
        except MalformedLLMOutputError as exc:
            logger.warning(
                f"Malformed Gemini output for {ticker} {quarter} {section_name} "
                f"(attempt {attempt + 1}/{llm_config.max_retries + 1}): {exc}"
            )
            last_error = exc
            user_message = f"{user_message}\n\n{prompt.retry_instruction}"

    raise last_error
