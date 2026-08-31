"""Phase 1 CLI: collect price history and earnings calendar for the configured
universe, validate coverage, and persist the tickers that pass.

Usage: python scripts/run_phase1_data_collection.py [--config config/config.yaml]
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from src.data_collection.earnings_calendar import (  # noqa: E402
    fetch_earnings_calendar,
    save_earnings_calendar,
)
from src.data_collection.price_loader import fetch_price_history, save_price_history  # noqa: E402
from src.data_collection.validation import (  # noqa: E402
    check_no_abnormal_gaps,
    check_no_duplicate_dates,
    validate_price_coverage,
)
from src.utils.config import AppConfig, DataCollectionConfig, load_config  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402
from src.utils.run_tracker import generate_run_id, save_run_config  # noqa: E402

logger = get_logger(__name__)

MIN_UNIVERSE_PASS_FRACTION = 0.90  # Phase 1 DoD: >=90% of universe tickers must pass


def _price_date_range(dc_cfg: DataCollectionConfig) -> tuple[date, date]:
    end = date.today()
    start = end - timedelta(days=dc_cfg.price_history_buffer_days)
    return start, end


def _collect_ticker(
    ticker: str, dc_cfg: DataCollectionConfig, num_quarters: int
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Fetch and validate one ticker's price history + earnings calendar.

    Returns None (and logs why) if the ticker fails the coverage/quality checks
    — a failing ticker must be excluded, never silently included with bad data.
    """
    start, end = _price_date_range(dc_cfg)
    try:
        price_df = fetch_price_history(
            ticker, start, end, dc_cfg.max_retries, dc_cfg.backoff_base_seconds
        )
        earnings_df = fetch_earnings_calendar(
            ticker, num_quarters, dc_cfg.max_retries, dc_cfg.backoff_base_seconds
        )
    except (RuntimeError, ValueError) as exc:
        logger.error(f"Skipping {ticker}: failed to fetch data: {exc}")
        return None

    for check in (
        check_no_duplicate_dates(price_df),
        check_no_abnormal_gaps(price_df),
        validate_price_coverage(price_df, start, end, dc_cfg.max_missing_pct),
    ):
        if not check.is_valid:
            logger.error(f"Skipping {ticker}: {check.message}")
            return None

    return price_df, earnings_df


def run_phase1(cfg: AppConfig) -> str:
    """Run Phase 1 end-to-end and return the run_id. Raises RuntimeError if
    fewer than MIN_UNIVERSE_PASS_FRACTION of the universe passes validation.
    """
    run_id = generate_run_id("phase1")
    passed_tickers: list[str] = []
    earnings_frames: list[pd.DataFrame] = []

    for ticker in cfg.universe.tickers:
        result = _collect_ticker(ticker, cfg.data_collection, cfg.universe.num_quarters)
        if result is None:
            continue
        price_df, earnings_df = result
        save_price_history(price_df, ticker, cfg.paths.raw_dir)
        earnings_frames.append(earnings_df)
        passed_tickers.append(ticker)
        logger.info(f"Collected {ticker}: {len(price_df)} price rows, {len(earnings_df)} quarters")

    pass_fraction = len(passed_tickers) / len(cfg.universe.tickers)
    logger.info(
        f"Phase 1 coverage: {len(passed_tickers)}/{len(cfg.universe.tickers)} "
        f"tickers passed ({pass_fraction:.1%})"
    )
    if pass_fraction < MIN_UNIVERSE_PASS_FRACTION:
        raise RuntimeError(
            f"Only {pass_fraction:.1%} of the universe passed Phase 1 validation, "
            f"below the required {MIN_UNIVERSE_PASS_FRACTION:.0%} DoD threshold."
        )

    combined_earnings = pd.concat(earnings_frames, ignore_index=True)
    save_earnings_calendar(combined_earnings, cfg.paths.raw_dir)
    save_run_config(
        run_id,
        cfg,
        cfg.paths.runs_dir,
        extra={"passed_tickers": passed_tickers, "total_tickers": len(cfg.universe.tickers)},
    )
    return run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_id = run_phase1(cfg)
    logger.info(f"Phase 1 complete: {run_id}")


if __name__ == "__main__":
    main()
