"""Pydantic contract for structured LLM feature-extraction output (Phase 4).

Never coerce or "fix" malformed model output to fit this schema — an invalid
response must surface as MalformedLLMOutputError so the caller can retry or
fail loudly (see implementation_guideline.md risk #2: "khong duoc tu y 'sua'
du lieu de fit schema").
"""

from __future__ import annotations

import json

from pydantic import BaseModel, Field, ValidationError

_CODE_FENCE_MARKER = "```"


class TopicFlags(BaseModel):
    macro_risk: bool
    competitive_pressure: bool
    cost_inflation: bool


class LLMFeatureOutput(BaseModel):
    guidance_specificity: int = Field(ge=1, le=5)
    hedging_ratio: float = Field(ge=0.0, le=1.0)
    tone_score: float = Field(ge=-1.0, le=1.0)
    topic_flags: TopicFlags


class MalformedLLMOutputError(ValueError):
    """Raised when raw LLM text is not valid JSON or fails schema validation."""


def _strip_code_fences(raw_text: str) -> str:
    """Remove a single wrapping ```json ... ``` or ``` ... ``` fence, if present."""
    stripped = raw_text.strip()
    if not stripped.startswith(_CODE_FENCE_MARKER):
        return stripped
    lines = stripped.splitlines()
    if lines and lines[0].startswith(_CODE_FENCE_MARKER):
        lines = lines[1:]
    if lines and lines[-1].startswith(_CODE_FENCE_MARKER):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def parse_llm_json(raw_text: str) -> LLMFeatureOutput:
    """Parse raw LLM response text into a validated LLMFeatureOutput.

    Strips one layer of markdown code fences if present, then requires
    strict JSON matching the schema. Raises MalformedLLMOutputError
    (including the original text) on any decode or validation failure —
    never coerces invalid data into a valid shape.
    """
    candidate = _strip_code_fences(raw_text)
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise MalformedLLMOutputError(
            f"LLM output is not valid JSON: {exc}. Raw text: {raw_text!r}"
        ) from exc
    try:
        return LLMFeatureOutput.model_validate(payload)
    except ValidationError as exc:
        raise MalformedLLMOutputError(
            f"LLM output failed schema validation: {exc}. Raw text: {raw_text!r}"
        ) from exc
