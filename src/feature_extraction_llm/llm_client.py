"""Anthropic Messages API wrapper for LLM feature extraction (Phase 4).

Two independent retry layers apply here:
  - with_backoff (inside _request_completion) retries transport/API-level
    failures (timeouts, 5xx, rate limits) on a single messages.create call.
  - the loop in call_llm_extract retries *malformed JSON content* by
    re-prompting with prompt.retry_instruction — a content-format problem,
    not a transport problem, so it is tracked and retried independently of
    the backoff budget above.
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
from src.utils.retry import with_backoff

logger = get_logger(__name__)


def _request_completion(
    client: Any,
    llm_config: LLMConfig,
    system_prompt: str,
    messages: list[dict[str, str]],
) -> str:
    """Call the Anthropic Messages API once (with transport-level backoff) and
    return the response's text content.
    """

    def _call() -> Any:
        return client.messages.create(
            model=llm_config.provider_model,
            system=system_prompt,
            temperature=llm_config.temperature,
            max_tokens=llm_config.max_output_tokens,
            messages=messages,
        )

    response = with_backoff(
        _call,
        max_retries=llm_config.max_retries,
        base_delay_seconds=llm_config.backoff_base_seconds,
        on_retry_context="anthropic.messages.create",
    )
    return response.content[0].text


def call_llm_extract(
    section_text: str,
    section_name: str,
    ticker: str,
    quarter: str,
    prompt: PromptTemplate,
    llm_config: LLMConfig,
    client: Any,
) -> LLMFeatureOutput:
    """Extract structured features from one transcript section via Claude.

    Retries up to llm_config.max_retries times when the model's response is
    not valid JSON matching LLMFeatureOutput, each time re-prompting with
    prompt.retry_instruction. Raises MalformedLLMOutputError if the output is
    still malformed after exhausting retries — never fabricates a fallback
    value (implementation_guideline.md risk #2).
    """
    user_message = prompt.user_prompt_template.format(
        section_name=section_name, ticker=ticker, quarter=quarter, section_text=section_text
    )
    messages: list[dict[str, str]] = [{"role": "user", "content": user_message}]
    last_error: MalformedLLMOutputError

    for attempt in range(llm_config.max_retries + 1):
        raw_text = _request_completion(client, llm_config, prompt.system_prompt, messages)
        try:
            return parse_llm_json(raw_text)
        except MalformedLLMOutputError as exc:
            logger.warning(
                f"Malformed LLM output for {ticker} {quarter} {section_name} "
                f"(attempt {attempt + 1}/{llm_config.max_retries + 1}): {exc}"
            )
            last_error = exc
            messages = messages + [
                {"role": "assistant", "content": raw_text},
                {"role": "user", "content": prompt.retry_instruction},
            ]

    raise last_error
