"""Keyed JSON cache for LLM extraction calls, keyed by (ticker, quarter,
section, prompt_version) so a pipeline re-run never pays for the same call
twice (implementation_guideline.md Phase 4 requirement).
"""

from __future__ import annotations

import json
from pathlib import Path


def build_cache_key(ticker: str, quarter: str, section: str, prompt_version: str) -> str:
    """Build a stable cache key for one (ticker, quarter, section, prompt_version) call."""
    return f"{ticker}_{quarter}_{section}_{prompt_version}"


def load_cached_result(key: str, cache_dir: Path) -> dict | None:
    """Return the cached payload for `key`, or None if it has not been cached yet."""
    cache_path = Path(cache_dir) / f"{key}.json"
    if not cache_path.exists():
        return None
    return json.loads(cache_path.read_text(encoding="utf-8"))


def save_cached_result(key: str, cache_dir: Path, payload: dict) -> None:
    """Write `payload` to {cache_dir}/{key}.json, creating the directory if needed."""
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{key}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
