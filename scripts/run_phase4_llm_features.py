"""Phase 4 CLI: extract structured linguistic features from each transcript
section via an LLM provider (Anthropic or Gemini, config.llm.provider), with
self-consistency averaging and caching. Metered usage (Anthropic, or Gemini's
paid tier) requires an explicit dry-run confirmation before any paid call is
made. Gemini's free tier is rate-limited (RPM/TPM/RPD) and may need several
daily re-runs to finish a large batch — cached extractions are never re-requested.

Usage: python scripts/run_phase4_llm_features.py [--config config/config.yaml] [--yes]
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from src.feature_extraction_llm.cache import (  # noqa: E402
    build_cache_key,
    load_cached_result,
    save_cached_result,
)
from src.feature_extraction_llm.dataset_fallback import load_static_transcript  # noqa: E402
from src.feature_extraction_llm.feature_schema import (  # noqa: E402
    LLMFeatureOutput,
    MalformedLLMOutputError,
)
from src.feature_extraction_llm.gemini_client import (  # noqa: E402
    DEFAULT_GEMINI_API_BASE,
    GeminiRestClient,
)
from src.feature_extraction_llm.gemini_client import (  # noqa: E402
    call_llm_extract as gemini_call_llm_extract,
)
from src.feature_extraction_llm.llm_client import (  # noqa: E402
    call_llm_extract as anthropic_call_llm_extract,
)
from src.feature_extraction_llm.prompt_loader import (
    PromptTemplate,
    load_prompt_version,
)  # noqa: E402
from src.feature_extraction_llm.self_consistency import run_self_consistency  # noqa: E402
from src.utils.config import AppConfig, LLMConfig, load_config  # noqa: E402
from src.utils.cost_estimator import (  # noqa: E402
    estimate_free_tier_pacing,
    estimate_llm_batch_cost,
    requires_payment_confirmation,
)
from src.utils.io import read_parquet, write_parquet  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402
from src.utils.rate_limiter import DailyQuotaExhaustedError, RateLimiter  # noqa: E402
from src.utils.run_tracker import generate_run_id, save_run_config  # noqa: E402

logger = get_logger(__name__)

MIN_EXTRACTION_SUCCESS_FRACTION = 0.95  # Phase 4 DoD: >=95% of parsed transcripts
API_KEY_ENV_VAR = {"anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY"}
SECTION_NAMES = ("prepared_remarks", "qa_section")


def _count_uncached_candidates(
    candidates: list[tuple[str, str]], prompt_version: str, cache_dir: Path
) -> int:
    """Count candidates with at least one section not yet cached.

    Used so the cost/pacing dry-run reflects what this run will actually pay
    for, rather than the full candidate count — a re-run where most
    transcripts are already cached would otherwise wildly overstate cost.
    """
    return sum(
        1
        for ticker, quarter in candidates
        if any(
            load_cached_result(build_cache_key(ticker, quarter, section, prompt_version), cache_dir)
            is None
            for section in SECTION_NAMES
        )
    )


def _confirm_run(num_transcripts: int, cfg: AppConfig, auto_confirm: bool) -> None:
    """Show a dry-run summary before any API call is made. Paid usage
    (Anthropic, or Gemini's paid tier) prints an estimated cost and requires
    explicit confirmation, raising SystemExit if declined — real money is at
    stake (implementation_guideline.md risk #4). Gemini's free tier has no
    cost, so it only prints how many days the RPD quota will take and proceeds
    without a confirmation prompt.
    """
    if requires_payment_confirmation(cfg.llm):
        estimate = estimate_llm_batch_cost(num_transcripts, cfg.llm)
        print(f"Phase 4 dry-run (PAID): {estimate.summary()}")
        if auto_confirm:
            return
        try:
            answer = input("Proceed with these API calls? [y/N] ").strip().lower()
        except EOFError:
            answer = ""
        if answer != "y":
            raise SystemExit("Aborted: pass --yes to confirm and proceed with the LLM batch.")
        return

    pacing = estimate_free_tier_pacing(num_transcripts, cfg.llm)
    print(f"Phase 4 dry-run (FREE tier, no cost): {pacing.summary()}")


def _require_api_key(provider: str) -> None:
    env_var = API_KEY_ENV_VAR[provider]
    if not os.environ.get(env_var):
        raise SystemExit(f"{env_var} is not set. Set it in .env or the environment.")


def _build_provider_client(cfg: AppConfig):
    if cfg.llm.provider == "anthropic":
        import anthropic

        return anthropic.Anthropic()
    return GeminiRestClient(
        api_key=os.environ["GEMINI_API_KEY"],
        api_base=cfg.llm.gemini_api_base or DEFAULT_GEMINI_API_BASE,
    )


def _build_rate_limiter(cfg: AppConfig) -> RateLimiter | None:
    """Only Gemini needs client-side rate limiting today (its free tier is far
    tighter than Anthropic's); returns None for Anthropic so the extract-fn
    dispatch below skips it entirely.
    """
    if cfg.llm.provider != "gemini":
        return None
    limits = cfg.llm.gemini_free_tier if cfg.llm.tier == "free" else cfg.llm.gemini_paid_tier
    state_path = Path(cfg.paths.processed_dir) / "gemini_rate_limit_state.json"
    return RateLimiter(
        limits.requests_per_minute, limits.tokens_per_minute, limits.requests_per_day, state_path
    )


def _build_extract_fn(
    ticker: str,
    quarter: str,
    section_name: str,
    section_text: str,
    prompt: PromptTemplate,
    llm_config: LLMConfig,
    client,
    rate_limiter: RateLimiter | None,
) -> Callable[[], LLMFeatureOutput]:
    """Return a zero-arg callable performing one extraction call, hiding the
    provider-specific call signature from self_consistency.run_self_consistency.
    """
    if llm_config.provider == "anthropic":
        return lambda: anthropic_call_llm_extract(
            section_text, section_name, ticker, quarter, prompt, llm_config, client
        )
    return lambda: gemini_call_llm_extract(
        section_text, section_name, ticker, quarter, prompt, llm_config, client, rate_limiter
    )


def _extract_section_features(
    ticker: str,
    quarter: str,
    section_name: str,
    section_text: str,
    prompt: PromptTemplate,
    llm_config: LLMConfig,
    client,
    rate_limiter: RateLimiter | None,
    cache_dir: Path,
) -> LLMFeatureOutput | None:
    """Return the self-consistency-aggregated features for one section, using
    the cache when available. Returns None (and logs) if extraction fails —
    callers must record this as a failure, never fabricate a placeholder value.
    Lets DailyQuotaExhaustedError propagate uncaught: that is not a per-section
    failure, it means the whole run must stop for today.
    """
    cache_key = build_cache_key(ticker, quarter, section_name, llm_config.prompt_version)
    cached = load_cached_result(cache_key, cache_dir)
    if cached is not None:
        return LLMFeatureOutput.model_validate(cached["features"])

    extract_fn = _build_extract_fn(
        ticker, quarter, section_name, section_text, prompt, llm_config, client, rate_limiter
    )
    try:
        aggregated, reliability = run_self_consistency(extract_fn, n=llm_config.self_consistency_n)
    except MalformedLLMOutputError as exc:
        logger.error(f"LLM extraction failed for {ticker} {quarter} {section_name}: {exc}")
        return None

    save_cached_result(
        cache_key, cache_dir, {"features": aggregated.model_dump(), "reliability": reliability}
    )
    return aggregated


def _flatten_section_features(section_name: str, output: LLMFeatureOutput) -> dict:
    flags = output.topic_flags
    return {
        f"{section_name}_guidance_specificity": output.guidance_specificity,
        f"{section_name}_hedging_ratio": output.hedging_ratio,
        f"{section_name}_tone_score": output.tone_score,
        f"{section_name}_topic_macro_risk": flags.macro_risk,
        f"{section_name}_topic_competitive_pressure": flags.competitive_pressure,
        f"{section_name}_topic_cost_inflation": flags.cost_inflation,
    }


def run_phase4(cfg: AppConfig, auto_confirm: bool) -> str:
    """Run Phase 4 end-to-end and return the run_id. Raises RuntimeError if the
    extraction success rate falls below the Phase 4 DoD threshold, or SystemExit
    if a free-tier daily quota is exhausted mid-run (re-run tomorrow to resume).
    """
    _require_api_key(cfg.llm.provider)

    run_id = generate_run_id("phase4")
    earnings_calendar = read_parquet(Path(cfg.paths.raw_dir) / "earnings_calendar.parquet")
    transcripts_dir = Path(cfg.paths.raw_dir) / "transcripts"
    cache_dir = Path(cfg.paths.processed_dir) / "llm_cache"
    prompt = load_prompt_version(cfg.llm.prompt_version)
    client = _build_provider_client(cfg)
    rate_limiter = _build_rate_limiter(cfg)

    candidates = [
        (row["ticker"], row["quarter"])
        for _, row in earnings_calendar.iterrows()
        if (transcripts_dir / f"{row['ticker']}_{row['quarter']}.json").exists()
    ]
    uncached_count = _count_uncached_candidates(candidates, cfg.llm.prompt_version, cache_dir)
    _confirm_run(uncached_count, cfg, auto_confirm)

    rows = []
    try:
        for ticker, quarter in candidates:
            transcript = load_static_transcript(ticker, quarter, transcripts_dir)
            section_texts = {
                "prepared_remarks": transcript.prepared_remarks,
                "qa_section": transcript.qa_section,
            }
            section_outputs = {
                section: _extract_section_features(
                    ticker, quarter, section, text, prompt, cfg.llm, client, rate_limiter, cache_dir
                )
                for section, text in section_texts.items()
            }
            if any(output is None for output in section_outputs.values()):
                continue

            row = {"ticker": ticker, "quarter": quarter}
            for section, output in section_outputs.items():
                row.update(_flatten_section_features(section, output))
            rows.append(row)
    except DailyQuotaExhaustedError as exc:
        raise SystemExit(
            f"{exc} Progress so far: {len(rows)}/{len(candidates)} transcripts fully "
            f"extracted this run (completed sections are cached and won't be re-requested)."
        ) from exc

    success_fraction = len(rows) / len(candidates) if candidates else 0.0
    logger.info(
        f"Phase 4 coverage: {len(rows)}/{len(candidates)} transcripts fully extracted "
        f"({success_fraction:.1%})"
    )
    if success_fraction < MIN_EXTRACTION_SUCCESS_FRACTION:
        raise RuntimeError(
            f"Only {success_fraction:.1%} of transcripts were fully extracted, below the "
            f"required {MIN_EXTRACTION_SUCCESS_FRACTION:.0%} DoD threshold."
        )

    write_parquet(pd.DataFrame(rows), Path(cfg.paths.processed_dir) / "llm_features.parquet")
    save_run_config(
        run_id,
        cfg,
        cfg.paths.runs_dir,
        extra={
            "num_events": len(rows),
            "total_candidates": len(candidates),
            "success_fraction": success_fraction,
        },
    )
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--yes", action="store_true", help="Skip the interactive cost confirmation")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_id = run_phase4(cfg, auto_confirm=args.yes)
    logger.info(f"Phase 4 complete: {run_id}")


if __name__ == "__main__":
    main()
