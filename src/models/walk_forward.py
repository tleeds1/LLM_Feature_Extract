"""Walk-forward (expanding-window) split logic for time-series model evaluation.

Pure business logic — no I/O. Never produces a random train/test split: every
fold's test quarter comes strictly after all of its train quarters.
"""

from __future__ import annotations

from dataclasses import dataclass


def quarter_sort_key(quarter: str) -> tuple[int, int]:
    """Parse a "YYYYQn" string (e.g. "2024Q1") into a (year, quarter_number) tuple
    suitable for chronological sorting.

    Raises ValueError if `quarter` does not match the expected format.
    """
    parts = quarter.split("Q")
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise ValueError(f"Malformed quarter string: {quarter!r}, expected 'YYYYQn'")

    year, quarter_number = int(parts[0]), int(parts[1])
    if quarter_number not in (1, 2, 3, 4):
        raise ValueError(f"Malformed quarter string: {quarter!r}, quarter number must be 1-4")
    return year, quarter_number


@dataclass(frozen=True)
class WalkForwardFold:
    train_quarters: tuple[str, ...]
    test_quarter: str


def generate_walk_forward_folds(
    quarters: list[str], min_train_quarters: int
) -> list[WalkForwardFold]:
    """Build expanding-window walk-forward folds from a list of quarters.

    Quarters are deduplicated and sorted chronologically via `quarter_sort_key`.
    For each index i >= min_train_quarters, one fold is produced with
    train_quarters = quarters[0:i] and test_quarter = quarters[i]. Returns an
    empty list if there are fewer than `min_train_quarters + 1` distinct quarters.
    """
    sorted_quarters = sorted(set(quarters), key=quarter_sort_key)
    if len(sorted_quarters) <= min_train_quarters:
        return []

    return [
        WalkForwardFold(
            train_quarters=tuple(sorted_quarters[:i]),
            test_quarter=sorted_quarters[i],
        )
        for i in range(min_train_quarters, len(sorted_quarters))
    ]
