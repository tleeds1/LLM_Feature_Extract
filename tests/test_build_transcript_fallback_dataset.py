"""Unit tests for the HuggingFace -> static-fallback transcript converter.
No network access — operates on synthetic in-memory rows only.
"""

from __future__ import annotations

import json
from datetime import date

from scripts.build_transcript_fallback_dataset import (
    ConversionStats,
    _convert_row,
    _parse_call_date,
    _tally_outcome,
)

QA_MARKERS = ["Questions & Answers", "Question-and-Answer Session"]

SAMPLE_CONTENT = (
    "Operator: Welcome to the call.\n"
    "CEO: Thank you, we had a great quarter.\n"
    "Questions & Answers\n"
    "Analyst: What about margins?\n"
    "CEO: Margins were strong.\n"
)


def test_parse_call_date_handles_common_formats():
    assert _parse_call_date("2024-11-23") == date(2024, 11, 23)
    assert _parse_call_date("2024-11-23T00:00:00") == date(2024, 11, 23)
    assert _parse_call_date("2024-11-23 00:00:00") == date(2024, 11, 23)


def test_convert_row_writes_expected_schema(tmp_path):
    row = {
        "symbol": "AAPL",
        "date": "2024-11-23",
        "content": SAMPLE_CONTENT,
        "_dataset_name": "test/ds",
    }

    outcome = _convert_row(row, tmp_path, QA_MARKERS)

    assert outcome == "written"
    out_path = tmp_path / "AAPL_2024Q4.json"
    assert out_path.exists()
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["ticker"] == "AAPL"
    assert payload["quarter"] == "2024Q4"
    assert payload["call_date"] == "2024-11-23"
    assert "Margins were strong" in payload["qa_section"]
    assert "great quarter" in payload["prepared_remarks"]
    assert payload["source"] == "huggingface:test/ds"
    assert payload["raw_text"] == SAMPLE_CONTENT


def test_convert_row_reports_parse_failure_without_writing(tmp_path):
    row = {
        "symbol": "AAPL",
        "date": "2024-11-23",
        "content": "No Q&A heading anywhere in this text.",
        "_dataset_name": "test/ds",
    }

    outcome = _convert_row(row, tmp_path, QA_MARKERS)

    assert outcome == "parse_failure"
    assert not (tmp_path / "AAPL_2024Q4.json").exists()


def test_convert_row_skips_existing_file_without_overwriting(tmp_path):
    existing_path = tmp_path / "AAPL_2024Q4.json"
    existing_path.write_text('{"marker": "do-not-overwrite"}', encoding="utf-8")
    row = {
        "symbol": "AAPL",
        "date": "2024-11-23",
        "content": SAMPLE_CONTENT,
        "_dataset_name": "test/ds",
    }

    outcome = _convert_row(row, tmp_path, QA_MARKERS)

    assert outcome == "already_exists"
    assert json.loads(existing_path.read_text(encoding="utf-8")) == {"marker": "do-not-overwrite"}


def test_tally_outcome_increments_correct_counter():
    stats = ConversionStats()

    _tally_outcome(stats, "written")
    _tally_outcome(stats, "written")
    _tally_outcome(stats, "parse_failure")
    _tally_outcome(stats, "already_exists")

    assert stats == ConversionStats(written=2, parse_failures=1, already_exists=1)
