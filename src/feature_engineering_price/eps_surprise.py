"""EPS surprise: how far actual EPS deviated from consensus estimate."""

from __future__ import annotations


def compute_eps_surprise(eps_actual: float, eps_consensus: float) -> float:
    """Return (eps_actual - eps_consensus) / abs(eps_consensus).

    Returns NaN when eps_consensus == 0 instead of raising ZeroDivisionError:
    the surprise ratio is undefined (not erroneous) when there is no consensus
    baseline to compare against.
    """
    if eps_consensus == 0:
        return float("nan")
    return (eps_actual - eps_consensus) / abs(eps_consensus)
