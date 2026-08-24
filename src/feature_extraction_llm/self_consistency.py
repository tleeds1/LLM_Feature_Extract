"""Aggregation logic for self-consistency LLM sampling (Phase 4). Pure
business logic — takes a callable and never talks to the API itself.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable
from dataclasses import asdict, dataclass

from src.feature_extraction_llm.feature_schema import LLMFeatureOutput, TopicFlags

_BOOLEAN_TOPIC_FIELDS = ("macro_risk", "competitive_pressure", "cost_inflation")


@dataclass
class FieldReliability:
    hedging_ratio_stdev: float
    tone_score_stdev: float
    guidance_specificity_stdev: float
    macro_risk_disagreement: float
    competitive_pressure_disagreement: float
    cost_inflation_disagreement: float


def _majority_vote(votes: list[bool]) -> bool:
    return sum(votes) > len(votes) / 2


def _disagreement_fraction(votes: list[bool]) -> float:
    votes_true = sum(votes)
    votes_false = len(votes) - votes_true
    return min(votes_true, votes_false) / len(votes)


def _aggregate_topic_flags(
    outputs: list[LLMFeatureOutput],
) -> tuple[TopicFlags, dict[str, float]]:
    aggregated_votes = {}
    disagreement = {}
    for field_name in _BOOLEAN_TOPIC_FIELDS:
        votes = [getattr(output.topic_flags, field_name) for output in outputs]
        aggregated_votes[field_name] = _majority_vote(votes)
        disagreement[f"{field_name}_disagreement"] = _disagreement_fraction(votes)
    return TopicFlags(**aggregated_votes), disagreement


def run_self_consistency(
    extract_fn: Callable[[], LLMFeatureOutput], n: int
) -> tuple[LLMFeatureOutput, dict[str, float]]:
    """Call extract_fn() exactly n times and aggregate into a single
    LLMFeatureOutput plus a per-field reliability report.

    hedging_ratio/tone_score are averaged; guidance_specificity is the
    rounded mean clipped back into [1, 5]; boolean topic flags use majority
    vote (votes_true > n/2). The reliability dict reports population stdev
    for the two float fields and the 1-5 int votes, plus a disagreement
    fraction (min(votes_true, votes_false) / n) per boolean topic flag —
    the "bao cao rieng ve variance/do on dinh" required by the Phase 4 DoD.
    """
    outputs = [extract_fn() for _ in range(n)]

    hedging_ratios = [output.hedging_ratio for output in outputs]
    tone_scores = [output.tone_score for output in outputs]
    guidance_scores = [output.guidance_specificity for output in outputs]
    topic_flags, topic_disagreement = _aggregate_topic_flags(outputs)

    aggregated_output = LLMFeatureOutput(
        guidance_specificity=min(5, max(1, round(statistics.mean(guidance_scores)))),
        hedging_ratio=statistics.mean(hedging_ratios),
        tone_score=statistics.mean(tone_scores),
        topic_flags=topic_flags,
    )
    reliability = FieldReliability(
        hedging_ratio_stdev=statistics.pstdev(hedging_ratios),
        tone_score_stdev=statistics.pstdev(tone_scores),
        guidance_specificity_stdev=statistics.pstdev(guidance_scores),
        **topic_disagreement,
    )
    return aggregated_output, asdict(reliability)
