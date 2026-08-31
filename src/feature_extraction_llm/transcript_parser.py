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
        normalized_line = _normalize_line(line).lower().rstrip(":")
        if normalized_line in normalized_markers:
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


# --- Fallback for transcripts with no standalone Q&A heading line ---------
#
# Some Motley Fool transcripts never print a "Questions & Answers" heading at
# all; the Q&A section is only signalled by the "Operator" speaker turn that
# hands off to the first analyst. This fallback is a heuristic, not an exact
# match, and was validated (see project history) against ~45 real transcripts
# with a small residual false-positive rate. Callers must record which method
# produced a split (see split_transcript's method return value) so downstream
# consumers can treat heuristic-derived splits differently from exact ones.

_SPEAKER_COLON_RE = re.compile(r"^([^:]{1,40}):\s+(.+)$")
_MAX_NAME_WORDS = 5


def _is_name_word(word: str) -> bool:
    if not word:
        return False
    if word.endswith(".") and len(word) <= 4 and word[0].isupper():  # initials: "J.", "A."
        return True
    if word.isupper():  # excludes acronyms/section labels like "DATE", "CEO"
        return False
    if not word[0].isupper():
        return False
    return any(c.islower() for c in word[1:])


def _parse_name_prefix(text: str) -> str | None:
    """Return the leading name if `text` consists ONLY of 1-5 proper-case
    name words (optionally comma-terminated), else None."""
    tokens = text.split(" ")
    name_tokens: list[str] = []
    for tok in tokens[:_MAX_NAME_WORDS]:
        if _is_name_word(tok.strip(",")):
            name_tokens.append(tok)
        else:
            break
    if not name_tokens:
        return None
    name = " ".join(name_tokens).rstrip(",")
    consumed = len(" ".join(name_tokens))
    if text[consumed:].lstrip():
        return None  # leftover text after the name-only prefix
    return name


def _extract_speaker_turns(lines: list[str]) -> list[tuple[int, str]]:
    """Identify (line_index, speaker) for each speaker turn, handling both
    fool.com conventions: 'Name: dialogue text' on one line, and a standalone
    short 'Name -- Title' (or bare 'Operator') label line whose dialogue
    follows on the next line."""
    turns: list[tuple[int, str]] = []
    for i, raw in enumerate(lines):
        line = raw.strip()
        if not line:
            continue
        if line == "Operator":
            turns.append((i, "Operator"))
            continue
        colon_match = _SPEAKER_COLON_RE.match(line)
        if colon_match:
            name = _parse_name_prefix(colon_match.group(1).strip())
            if name:
                turns.append((i, name))
                continue
        if len(line) < 100 and " -- " in line:
            name = _parse_name_prefix(line.split(" -- ", 1)[0])
            if name:
                turns.append((i, name))
    return turns


def find_operator_fallback_boundary(
    lines: list[str],
    min_operator_occurrences: int = 3,
    max_first_position_frac: float = 0.85,
    new_speaker_window: int = 6,
    min_new_speakers: int = 2,
) -> int | None:
    """Heuristic Q&A boundary: the earliest 'Operator' turn that (a) recurs
    at least `min_operator_occurrences` times total (real per-question Q&A
    management, not just a single opening/closing remark), (b) isn't in the
    last `max_first_position_frac` of the document, and (c) is immediately
    followed by a flood of brand-new speakers (real analysts, not the same
    executives continuing their prepared remarks). Returns None — a clean,
    safe failure — when the pattern doesn't clearly hold.
    """
    turns = _extract_speaker_turns(lines)
    operator_positions = [pos for pos, (_, speaker) in enumerate(turns) if speaker == "Operator"]
    if len(operator_positions) < min_operator_occurrences:
        return None

    seen: set[str] = set()
    for pos, (line_index, speaker) in enumerate(turns):
        if speaker != "Operator":
            seen.add(speaker)
            continue
        if line_index / len(lines) > max_first_position_frac:
            continue
        later_operator_count = sum(1 for p in operator_positions if p > pos)
        if later_operator_count < min_operator_occurrences - 1:
            continue
        window = turns[pos + 1 : pos + 1 + new_speaker_window]
        new_speaker_count = sum(1 for _, spk in window if spk != "Operator" and spk not in seen)
        if new_speaker_count >= min_new_speakers:
            return line_index
    return None


_TRANSCRIPT_START_MARKERS = {"full conference call transcript", "prepared remarks"}


def find_nflx_interview_boundary(lines: list[str]) -> int | None:
    """Heuristic Q&A boundary for Netflix's "earnings interview" format,
    which never has a standalone Q&A heading and often has NO separate
    prepared-remarks monologue at all — executives answer analyst questions
    from the very first turn. Deliberately scoped to NFLX only (see
    split_transcript's `ticker` gating) because it assumes a format specific
    to Netflix's own transcripts; applying it to other companies' calls
    would misclassify real prepared remarks as Q&A.

    Anchors on the "Full Conference Call Transcript" / "Prepared Remarks"
    marker line, then: if the first turn after it contains "welcome" (every
    observed NFLX IR-host intro does), the boundary is the *second* turn
    (the intro is not Q&A); otherwise the transcript starts directly with
    an executive answering, so the boundary is the first turn itself.
    Returns None if no anchor or turn can be found.
    """
    anchor = None
    for i, line in enumerate(lines):
        if line.strip().lower().rstrip(":") in _TRANSCRIPT_START_MARKERS:
            anchor = i + 1
            break
    if anchor is None:
        return None

    turns = [(idx + anchor, speaker) for idx, speaker in _extract_speaker_turns(lines[anchor:])]
    if not turns:
        return None

    first_turn_line = turns[0][0]
    first_turn_end = turns[1][0] if len(turns) > 1 else len(lines)
    first_turn_text = " ".join(lines[first_turn_line:first_turn_end]).lower()
    if "welcome" in first_turn_text and len(turns) > 1:
        return turns[1][0]
    return first_turn_line


def split_transcript(
    full_text: str, qa_heading_markers: list[str], ticker: str | None = None
) -> tuple[str, str, str]:
    """Split a transcript into (prepared_remarks, qa_section, method).

    Tries the exact heading match first (method="exact_heading"); if no
    heading line is found, falls back to the Operator-turn heuristic
    (method="operator_fallback"); if that also fails and `ticker == "NFLX"`,
    tries the Netflix-specific interview-format heuristic
    (method="nflx_interview_fallback" — see find_nflx_interview_boundary).
    Raises TranscriptParseError if nothing resolves the boundary.
    """
    try:
        prepared, qa = split_prepared_remarks_and_qa(full_text, qa_heading_markers)
        return prepared, qa, "exact_heading"
    except TranscriptParseError:
        pass

    lines = full_text.splitlines()
    boundary = find_operator_fallback_boundary(lines)
    if boundary is not None:
        prepared_remarks = "\n".join(lines[:boundary]).strip()
        qa_section = "\n".join(lines[boundary:]).strip()
        return prepared_remarks, qa_section, "operator_fallback"

    if ticker == "NFLX":
        boundary = find_nflx_interview_boundary(lines)
        if boundary is not None:
            prepared_remarks = "\n".join(lines[:boundary]).strip()
            qa_section = "\n".join(lines[boundary:]).strip()
            return prepared_remarks, qa_section, "nflx_interview_fallback"

    raise TranscriptParseError(
        f"No Q&A heading marker found among {qa_heading_markers!r}, and no fallback "
        "heuristic could resolve a boundary"
    )
