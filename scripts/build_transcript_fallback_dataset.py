"""One-time data-prep utility: convert a public HuggingFace earnings-call
transcript dataset into the static fallback schema Phase 2 reads
(data/raw/transcripts_fallback/{ticker}_{quarter}.json), for tickers/quarters
where a Motley Fool URL isn't configured in config/transcript_urls.yaml.

Not one of the seven pipeline phases — run this once (or whenever you want to
refresh the fallback set) before `python scripts/run_phase2_transcripts.py`.

Default dataset: kurry/sp500_earnings_transcripts (33k+ transcripts, 685
companies, 2005-2025) — one raw `content` field per call, which this script
splits into prepared_remarks/qa_section using the same parser Phase 2 uses
for scraped transcripts (src/feature_extraction_llm/transcript_parser.py).
Coverage note: this and similar public datasets lag real time by months, so
they will NOT cover your most recent 1-3 quarters — those still need a
Motley Fool URL in config/transcript_urls.yaml or will show up as Phase 2
failures (see data/processed/phase2_failures.json).

Usage: python scripts/build_transcript_fallback_dataset.py [--config config/config.yaml]
       [--dataset-name kurry/sp500_earnings_transcripts] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_collection.earnings_calendar import label_quarter  # noqa: E402
from src.feature_extraction_llm.transcript_parser import (  # noqa: E402
    TranscriptParseError,
    split_transcript,
)
from src.utils.config import AppConfig, load_config  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402

logger = get_logger(__name__)

DEFAULT_DATASET_NAME = "kurry/sp500_earnings_transcripts"


@dataclass
class ConversionStats:
    written: int = 0
    parse_failures: int = 0
    already_exists: int = 0


def _parse_call_date(raw_date: str) -> date:
    """The dataset's date field is a timestamp string of unspecified exact
    format; only the calendar date matters for quarter labeling, so parse
    leniently via pandas rather than assuming one datetime.fromisoformat shape.
    """
    return pd.Timestamp(raw_date).date()


def _convert_row(row: dict, static_dataset_path: Path, qa_heading_markers: list[str]) -> str:
    """Convert one dataset row to a fallback JSON file. Returns "written",
    "parse_failure", or "already_exists" so the caller can tally results.
    """
    ticker = row["symbol"]
    call_date = _parse_call_date(row["date"])
    quarter = label_quarter(call_date)
    out_path = static_dataset_path / f"{ticker}_{quarter}.json"
    if out_path.exists():
        return "already_exists"

    try:
        prepared_remarks, qa_section, qa_split_method = split_transcript(
            row["content"], qa_heading_markers, ticker=ticker
        )
    except TranscriptParseError as exc:
        logger.warning(f"Could not split {ticker} {quarter} (call date {call_date}): {exc}")
        return "parse_failure"

    payload = {
        "ticker": ticker,
        "quarter": quarter,
        "call_date": call_date.isoformat(),
        "prepared_remarks": prepared_remarks,
        "qa_section": qa_section,
        "source": f"huggingface:{row['_dataset_name']}",
        "scrape_timestamp": datetime.now(timezone.utc).isoformat(),
        "raw_text": row["content"],
        "qa_split_method": qa_split_method,
    }
    static_dataset_path.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return "written"


def build_fallback_dataset(cfg: AppConfig, dataset_name: str, limit: int | None) -> ConversionStats:
    from datasets import load_dataset

    universe = set(cfg.universe.tickers)
    static_dataset_path = Path(cfg.transcripts.static_dataset_path)
    stats = ConversionStats()

    dataset = load_dataset(dataset_name, split="train", streaming=True)
    matched = 0
    for row in dataset:
        if row["symbol"] not in universe:
            continue
        row["_dataset_name"] = dataset_name
        _tally_outcome(
            stats, _convert_row(row, static_dataset_path, cfg.transcripts.qa_heading_markers)
        )
        matched += 1
        if limit is not None and matched >= limit:
            break

    return stats


def _tally_outcome(stats: ConversionStats, outcome: str) -> None:
    if outcome == "written":
        stats.written += 1
    elif outcome == "parse_failure":
        stats.parse_failures += 1
    else:
        stats.already_exists += 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET_NAME)
    parser.add_argument(
        "--limit", type=int, default=None, help="Stop after N matching rows (testing)"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    stats = build_fallback_dataset(cfg, args.dataset_name, args.limit)
    logger.info(
        f"Fallback dataset build complete: {stats.written} written, "
        f"{stats.parse_failures} parse failures, {stats.already_exists} already existed."
    )


if __name__ == "__main__":
    main()
