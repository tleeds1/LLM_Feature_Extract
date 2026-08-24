"""Look-ahead bias audit: verifies feature cutoff dates never reach into the
future relative to the event they're predicting.
"""

from __future__ import annotations

import pandas as pd


def audit_no_lookahead(
    df: pd.DataFrame, as_of_col: str = "as_of_date", event_col: str = "announcement_date"
) -> list[str]:
    """Return a human-readable violation message for every row where
    df[as_of_col] >= df[event_col] (the feature cutoff is not strictly before
    the event it's meant to predict).

    An empty list means the DataFrame is clean.
    """
    violations = df.loc[df[as_of_col] >= df[event_col]]
    messages = []
    for idx, row in violations.iterrows():
        messages.append(
            f"Row {idx}: {as_of_col}={row[as_of_col]} is not strictly before "
            f"{event_col}={row[event_col]}"
        )
    return messages
