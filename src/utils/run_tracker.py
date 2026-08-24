"""Per-run reproducibility logging: every phase script snapshots its config
and key parameters to runs/{run_id}/config.json before doing any work.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils.config import AppConfig


def generate_run_id(prefix: str) -> str:
    """Build a sortable, human-readable run id like 'phase5_20260823T142233Z'."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{timestamp}"


def save_run_config(
    run_id: str,
    config: AppConfig,
    runs_dir: Path | str,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Persist the full config plus any run-specific extras to runs/{run_id}/config.json.

    Returns the path written, so callers can log it.
    """
    run_dir = Path(runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "config": json.loads(config.model_dump_json()),
        "extra": extra or {},
    }
    config_path = run_dir / "config.json"
    config_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return config_path
