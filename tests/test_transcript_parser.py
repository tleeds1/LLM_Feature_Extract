"""Unit tests for src/feature_extraction_llm/transcript_parser.py using 5
fixture transcripts that simulate real-world formatting quirks (see
config/config.yaml transcripts.qa_heading_markers for the marker list)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.feature_extraction_llm.transcript_parser import (
    TranscriptParseError,
    split_prepared_remarks_and_qa,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "transcripts"
QA_HEADING_MARKERS = [
    "Questions & Answers",
    "Questions and Answers",
    "Question-and-Answer Session",
    "Q&A Session",
    "Q&A",
]


def _load_fixture(name: str) -> str:
    return (FIXTURES_DIR / name).read_text(encoding="utf-8")


def test_split_standard_heading():
    prepared, qa = split_prepared_remarks_and_qa(
        _load_fixture("fixture1_standard.txt"), QA_HEADING_MARKERS
    )
    assert "raising full-year guidance" in prepared
    assert "Jane Smith" in qa
    assert "Questions & Answers" not in prepared
    assert "Questions & Answers" not in qa


def test_split_variant_heading():
    prepared, qa = split_prepared_remarks_and_qa(
        _load_fixture("fixture2_variant.txt"), QA_HEADING_MARKERS
    )
    assert "reiterating our full-year outlook" in prepared
    assert "Mark Lee" in qa
    assert "Question-and-Answer Session" not in prepared
    assert "Question-and-Answer Session" not in qa


def test_split_lowercase_irregular_spacing_heading():
    prepared, qa = split_prepared_remarks_and_qa(
        _load_fixture("fixture3_lowercase.txt"), QA_HEADING_MARKERS
    )
    assert "record bookings" in prepared
    assert "Priya Rao" in qa
    assert "ANSWERS" not in prepared
    assert "ANSWERS" not in qa


def test_split_html_wrapped_heading():
    prepared, qa = split_prepared_remarks_and_qa(
        _load_fixture("fixture4_html.txt"), QA_HEADING_MARKERS
    )
    assert "accelerating cloud revenue growth" in prepared
    assert "Tom Wu" in qa
    assert "<h2>" not in prepared
    assert "<h2>" not in qa


def test_split_raises_when_no_marker_found():
    with pytest.raises(TranscriptParseError):
        split_prepared_remarks_and_qa(_load_fixture("fixture5_no_marker.txt"), QA_HEADING_MARKERS)
