"""I/O for the static transcript fallback dataset and raw transcript
persistence (Phase 2 output schema: data/raw/transcripts/{ticker}_{quarter}.json).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from src.utils.logging_setup import get_logger

logger = get_logger(__name__)


@dataclass
class RawTranscript:
    ticker: str
    quarter: str
    call_date: str
    prepared_remarks: str
    qa_section: str
    source: str
    scrape_timestamp: str
    raw_text: str
    # How prepared_remarks/qa_section were split: "exact_heading" (a literal
    # "Questions & Answers"-style heading line was found) or "operator_fallback"
    # (heuristic based on Operator speaker-turn recurrence — see
    # transcript_parser.find_operator_fallback_boundary for its validated but
    # non-zero false-positive rate). Downstream consumers should treat the two
    # differently rather than assume every split is equally reliable.
    qa_split_method: str = "exact_heading"


def load_static_transcript(
    ticker: str, quarter: str, static_dataset_path: Path
) -> RawTranscript | None:
    """Look up a fallback transcript from the static dataset.

    Returns None if no matching file exists — this is a fallback lookup, not
    a hard failure; the caller (source_priority orchestration) decides how to
    proceed when both scrape and fallback are unavailable.
    """
    file_path = Path(static_dataset_path) / f"{ticker}_{quarter}.json"
    if not file_path.exists():
        logger.info(f"No static fallback transcript found at {file_path}")
        return None
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    return RawTranscript(
        ticker=payload["ticker"],
        quarter=payload["quarter"],
        call_date=payload["call_date"],
        prepared_remarks=payload["prepared_remarks"],
        qa_section=payload["qa_section"],
        source=payload.get("source", "static_dataset"),
        scrape_timestamp=payload.get("scrape_timestamp", ""),
        raw_text=payload.get("raw_text", ""),
        qa_split_method=payload.get("qa_split_method", "exact_heading"),
    )


def save_raw_transcript(transcript: RawTranscript, raw_dir: Path) -> Path:
    """Persist a RawTranscript to {raw_dir}/transcripts/{ticker}_{quarter}.json.

    Includes raw_text alongside the parsed sections for audit, per the Phase 2
    requirement to keep raw and parsed data side by side.
    """
    out_dir = Path(raw_dir) / "transcripts"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{transcript.ticker}_{transcript.quarter}.json"
    out_path.write_text(json.dumps(asdict(transcript), indent=2), encoding="utf-8")
    return out_path
