"""Cost/pacing estimation for the LLM feature extraction batch (Phase 4).

Used to warn the user before any paid call is made (implementation_guideline.md
risk #4: self-consistency N=3 x 2 sections x many transcripts can multiply cost
unexpectedly) and, on Gemini's free tier, to show how many days a batch will
take under the requests-per-day quota.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.utils.config import LLMConfig

SECTIONS_PER_TRANSCRIPT = 2  # prepared_remarks + qa_section


def total_api_calls(num_transcripts: int, llm_config: LLMConfig) -> int:
    """Total API calls a full Phase 4 batch will make for num_transcripts."""
    return num_transcripts * SECTIONS_PER_TRANSCRIPT * llm_config.self_consistency_n


def resolve_pricing_usd_per_1k(llm_config: LLMConfig) -> tuple[float, float]:
    """Return (cost_per_1k_input, cost_per_1k_output) for the active provider/tier.

    Gemini's free tier is not metered, so it resolves to (0.0, 0.0) — there is
    no dollar cost to estimate, only a requests-per-day pacing limit.
    """
    if llm_config.provider == "anthropic":
        pricing = llm_config.anthropic_pricing
        return pricing.cost_per_1k_input_tokens_usd, pricing.cost_per_1k_output_tokens_usd
    if llm_config.tier == "free":
        return 0.0, 0.0
    pricing = llm_config.gemini_paid_tier
    return pricing.cost_per_1k_input_tokens_usd, pricing.cost_per_1k_output_tokens_usd


def requires_payment_confirmation(llm_config: LLMConfig) -> bool:
    """True when real money is at stake and Phase 4 must show a dry-run cost
    estimate and require explicit confirmation before calling the API —
    Anthropic (always metered) or Gemini on the paid tier.
    """
    return llm_config.provider == "anthropic" or llm_config.tier == "paid"


@dataclass(frozen=True)
class CostEstimate:
    num_transcripts: int
    total_calls: int
    estimated_usd: float

    def summary(self) -> str:
        return (
            f"{self.num_transcripts} transcripts x {SECTIONS_PER_TRANSCRIPT} sections "
            f"x self-consistency N -> {self.total_calls} API calls, "
            f"estimated cost ${self.estimated_usd:.2f}"
        )


def estimate_llm_batch_cost(num_transcripts: int, llm_config: LLMConfig) -> CostEstimate:
    """Estimate total API calls and USD cost for extracting features from
    num_transcripts transcripts under the active provider/tier pricing.
    """
    total_calls = total_api_calls(num_transcripts, llm_config)
    cost_per_1k_input, cost_per_1k_output = resolve_pricing_usd_per_1k(llm_config)
    input_cost = total_calls * llm_config.est_input_tokens_per_call / 1000 * cost_per_1k_input
    output_cost = total_calls * llm_config.est_output_tokens_per_call / 1000 * cost_per_1k_output
    return CostEstimate(
        num_transcripts=num_transcripts,
        total_calls=total_calls,
        estimated_usd=input_cost + output_cost,
    )


@dataclass(frozen=True)
class FreeTierPacingEstimate:
    total_calls: int
    requests_per_day: int
    estimated_days: int

    def summary(self) -> str:
        return (
            f"{self.total_calls} API calls needed, {self.requests_per_day}/day free-tier "
            f"quota -> ~{self.estimated_days} day(s) to complete (re-run this script daily "
            f"to resume; cached extractions are never re-requested)"
        )


def estimate_free_tier_pacing(
    num_transcripts: int, llm_config: LLMConfig
) -> FreeTierPacingEstimate:
    """Estimate how many days a Gemini free-tier batch will take to finish
    under the configured requests-per-day quota.
    """
    total_calls = total_api_calls(num_transcripts, llm_config)
    requests_per_day = llm_config.gemini_free_tier.requests_per_day
    estimated_days = -(-total_calls // requests_per_day)  # ceil division
    return FreeTierPacingEstimate(
        total_calls=total_calls, requests_per_day=requests_per_day, estimated_days=estimated_days
    )
