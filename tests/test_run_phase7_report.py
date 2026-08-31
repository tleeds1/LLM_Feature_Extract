"""Unit tests for run_phase7_report's Data-section lineage lookup and the
robustness-wording logic, covering the two real bugs found by inspection:
the "no longer significant" wording implying a transition that never
happened, and the Data section placeholders never being filled in.
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.run_phase7_report import _find_latest_run, _format_data_section, _robustness_text


def _write_run(runs_dir: Path, run_id: str, extra: dict) -> None:
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(
        json.dumps({"run_id": run_id, "config": {}, "extra": extra}), encoding="utf-8"
    )


def test_find_latest_run_picks_most_recent_by_run_id(tmp_path):
    _write_run(tmp_path, "phase1_20260101T000000Z", {"n": 1})
    _write_run(tmp_path, "phase1_20260825T000000Z", {"n": 2})

    latest = _find_latest_run(tmp_path, "phase1")

    assert latest["extra"]["n"] == 2


def test_format_data_section_reads_coverage_from_each_phase(tmp_path):
    _write_run(
        tmp_path,
        "phase1_20260825T000000Z",
        {"passed_tickers": ["AAPL", "MSFT"], "total_tickers": 2},
    )
    _write_run(tmp_path, "phase2_20260825T000000Z", {"success_fraction": 0.635})
    _write_run(tmp_path, "phase4_20260825T000000Z", {"success_fraction": 1.0})

    data_section = _format_data_section(tmp_path)

    assert data_section["price_coverage"] == "2/2 tickers passed (100.0%)"
    assert data_section["transcript_parse_rate"] == "63.5%"
    assert data_section["llm_extraction_rate"] == "100.0%"


def test_robustness_text_still_significant_when_both_significant():
    summary = {
        "bootstrap_delta_ic": {"significant": True},
        "robustness_bootstrap_delta_ic": {"significant": True},
        "num_events_excluded_as_outliers": 2,
    }

    assert _robustness_text(summary) == "2 events excluded; still significant."


def test_robustness_text_no_longer_significant_when_robustness_check_flips_it():
    summary = {
        "bootstrap_delta_ic": {"significant": True},
        "robustness_bootstrap_delta_ic": {"significant": False},
        "num_events_excluded_as_outliers": 2,
    }

    assert _robustness_text(summary) == "2 events excluded; no longer significant."


def test_robustness_text_still_not_significant_when_neither_was_significant():
    # Regression test: the original code said "no longer significant" here too,
    # implying a transition that never happened since it was never significant.
    summary = {
        "bootstrap_delta_ic": {"significant": False},
        "robustness_bootstrap_delta_ic": {"significant": False},
        "num_events_excluded_as_outliers": 2,
    }

    assert _robustness_text(summary) == "2 events excluded; still not significant."


def test_robustness_text_now_significant_when_outliers_were_suppressing_it():
    summary = {
        "bootstrap_delta_ic": {"significant": False},
        "robustness_bootstrap_delta_ic": {"significant": True},
        "num_events_excluded_as_outliers": 2,
    }

    assert (
        _robustness_text(summary)
        == "2 events excluded; now significant (was not significant in the primary run)."
    )
