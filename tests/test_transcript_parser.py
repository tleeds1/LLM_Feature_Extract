"""Unit tests for src/feature_extraction_llm/transcript_parser.py using 5
fixture transcripts that simulate real-world formatting quirks (see
config/config.yaml transcripts.qa_heading_markers for the marker list)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.feature_extraction_llm.transcript_parser import (
    TranscriptParseError,
    find_nflx_interview_boundary,
    find_operator_fallback_boundary,
    split_prepared_remarks_and_qa,
    split_transcript,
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


def test_split_transcript_prefers_exact_heading():
    prepared, qa, method = split_transcript(
        _load_fixture("fixture1_standard.txt"), QA_HEADING_MARKERS
    )
    assert method == "exact_heading"
    assert "raising full-year guidance" in prepared
    assert "Jane Smith" in qa


# --- Operator-turn fallback (no standalone Q&A heading present) -----------
#
# fool.com sometimes never prints a heading line; the Q&A start is only
# signalled by the Operator speaker turn handing off to the first analyst.
# These fixtures mirror three real patterns found while validating the
# heuristic against ~45 live transcripts: a genuine hand-off (should match),
# an Operator who only ever appears in closing remarks (must NOT match), and
# an opening welcome sequence that also introduces 2 new speakers (must NOT
# match, since the real analysts never actually show up).

_FALLBACK_GOOD = """\
Jane Doe: Good afternoon, welcome to the call.
John Roe: Revenue grew 10% year over year.
Jane Doe: Thank you, John. We'll now move to Q&A.
Operator: Our first question comes from the line of Alice Analyst.
Alice Analyst: Thanks, can you unpack the margin outlook?
John Roe: Sure, margins should hold steady.
Operator: Our next question comes from the line of Bob Analyst.
Bob Analyst: What about international growth?
John Roe: International remains strong.
Operator: Our next question comes from the line of Carol Analyst.
Carol Analyst: Any update on capex?
John Roe: Capex guidance is unchanged.
"""

_FALLBACK_CLOSING_ONLY = """\
Jane Doe: Good afternoon, welcome to the call.
John Roe: Revenue grew 10% year over year.
Jane Doe: We are pleased with our progress this quarter.
John Roe: Margins expanded across every segment we operate in.
Jane Doe: Thanks everyone, that concludes our prepared remarks for today.
Operator: This concludes the question and answer session.
Operator: Thank you for joining, you may now disconnect.
"""

_FALLBACK_OPENING_WELCOME = """\
Operator: Hello, and welcome to the earnings conference call.
Jane Doe: Thank you, operator. Good afternoon everyone.
John Roe: Revenue grew 10% year over year and margins expanded nicely.
Jane Doe: We remain confident in our full-year outlook.
John Roe: Thanks everyone for joining today's call.
"""


def test_operator_fallback_detects_real_handoff():
    lines = _FALLBACK_GOOD.splitlines()
    boundary = find_operator_fallback_boundary(lines)
    assert boundary is not None
    assert lines[boundary].startswith("Operator: Our first question")


def test_operator_fallback_ignores_closing_only_operator():
    lines = _FALLBACK_CLOSING_ONLY.splitlines()
    assert find_operator_fallback_boundary(lines) is None


def test_operator_fallback_ignores_opening_welcome():
    lines = _FALLBACK_OPENING_WELCOME.splitlines()
    assert find_operator_fallback_boundary(lines) is None


def test_operator_fallback_requires_minimum_occurrences():
    lines = _load_fixture("fixture5_no_marker.txt").splitlines()
    assert find_operator_fallback_boundary(lines) is None


def test_split_transcript_uses_operator_fallback_when_no_heading():
    prepared, qa, method = split_transcript(_FALLBACK_GOOD, QA_HEADING_MARKERS)
    assert method == "operator_fallback"
    assert "Alice Analyst" in qa
    assert "Alice Analyst" not in prepared


def test_split_transcript_raises_when_neither_method_resolves():
    with pytest.raises(TranscriptParseError):
        split_transcript(_FALLBACK_CLOSING_ONLY, QA_HEADING_MARKERS)


# --- NFLX interview-format fallback ---------------------------------------
#
# Netflix's "earnings interview" transcripts never use the Operator-turn
# convention at all. Two real sub-shapes were found while validating against
# NFLX's actual quarters: an IR host's welcome turn followed directly by an
# executive's answer (no separate prepared remarks), and a condensed excerpt
# that has no welcome turn and starts directly mid-answer.

_NFLX_WITH_WELCOME = """\
Full Conference Call Transcript
Spencer Wang: Good afternoon, and welcome to the earnings interview. Joining me are our co-CEOs.
Ted Sarandos: Thanks, Spencer. We are pleased with our momentum this quarter across every region.
Spencer Wang: Our next question comes from Alice Analyst.
Ted Sarandos: Sure, happy to unpack that for you.
"""

_NFLX_NO_WELCOME = """\
Full Conference Call Transcript
Gregory Peters: We find it useful to talk about our long-term aspirations here.
Theodore Sarandos: Looking ahead, we're focused on improving the core business.
"""


def test_nflx_fallback_skips_welcome_turn_when_present():
    lines = _NFLX_WITH_WELCOME.splitlines()
    boundary = find_nflx_interview_boundary(lines)
    assert boundary is not None
    assert lines[boundary].startswith("Ted Sarandos:")


def test_nflx_fallback_starts_at_first_turn_when_no_welcome():
    lines = _NFLX_NO_WELCOME.splitlines()
    boundary = find_nflx_interview_boundary(lines)
    assert boundary is not None
    assert lines[boundary].startswith("Gregory Peters:")


def test_nflx_fallback_not_used_for_other_tickers():
    # Same content, but without ticker="NFLX" the operator/exact methods
    # still fail and split_transcript must not silently apply the NFLX rule.
    with pytest.raises(TranscriptParseError):
        split_transcript(_NFLX_WITH_WELCOME, QA_HEADING_MARKERS)


def test_split_transcript_uses_nflx_fallback_when_ticker_matches():
    prepared, qa, method = split_transcript(_NFLX_WITH_WELCOME, QA_HEADING_MARKERS, ticker="NFLX")
    assert method == "nflx_interview_fallback"
    assert "Alice Analyst" in qa
    assert "Alice Analyst" not in prepared
