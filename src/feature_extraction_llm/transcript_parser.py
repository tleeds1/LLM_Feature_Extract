"""Business logic for splitting an earnings-call transcript into prepared
remarks and Q&A sections. Pure functions only — no file or network I/O.
"""

from __future__ import annotations

import re

_HTML_TAG_PATTERN = re.compile(r"<[^>]+>")


class TranscriptParseError(ValueError):
    """Raised when no configured Q&A heading marker is found in the transcript."""


def _normalize_line(line: str) -> str:
    """Strip HTML tags and collapse whitespace so a heading line can be matched
    regardless of surrounding markup or irregular spacing.
    """
    without_tags = _HTML_TAG_PATTERN.sub("", line)
    return " ".join(without_tags.split())


def _find_heading_line_index(lines: list[str], qa_heading_markers: list[str]) -> int | None:
    """Return the index of the first line that exactly matches (case-insensitive,
    after normalization) any marker, or None if no line matches.
    """
    normalized_markers = {" ".join(marker.split()).lower() for marker in qa_heading_markers}
    for line_index, line in enumerate(lines):
        if _normalize_line(line).lower() in normalized_markers:
            return line_index
    return None


def split_prepared_remarks_and_qa(full_text: str, qa_heading_markers: list[str]) -> tuple[str, str]:
    """Split a transcript into (prepared_remarks, qa_section).

    Scans lines top-down for the first standalone heading line — after
    stripping HTML tags and collapsing whitespace — that matches one of
    qa_heading_markers exactly, case-insensitively. Everything before that
    line is prepared_remarks; everything after it (excluding the heading
    itself) is qa_section.

    Raises TranscriptParseError if no marker is found — callers must log this
    and record a parse failure rather than silently skipping the transcript.
    """
    lines = full_text.splitlines()
    heading_index = _find_heading_line_index(lines, qa_heading_markers)
    if heading_index is None:
        raise TranscriptParseError(f"No Q&A heading marker found among {qa_heading_markers!r}")
    prepared_remarks = "\n".join(lines[:heading_index]).strip()
    qa_section = "\n".join(lines[heading_index + 1 :]).strip()
    return prepared_remarks, qa_section
