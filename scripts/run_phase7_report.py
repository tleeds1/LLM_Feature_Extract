"""Phase 7 CLI: render the Phase 6 evaluation summary into a filled research
note under reports/, using reports/research_note.md as the fixed narrative
template (hypothesis, method, limitations don't change per run).

Usage: python scripts/run_phase7_report.py --phase6-run-id <run_id> [--config config/config.yaml]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import AppConfig, load_config  # noqa: E402
from src.utils.logging_setup import get_logger  # noqa: E402

logger = get_logger(__name__)


def _load_run_json(runs_dir: Path, run_id: str, filename: str) -> dict:
    path = Path(runs_dir) / run_id / filename
    if not path.exists():
        raise FileNotFoundError(f"Expected {path} from run {run_id}; was it run to completion?")
    return json.loads(path.read_text(encoding="utf-8"))


def _format_results_table(summary: dict) -> str:
    baseline, augmented = summary["baseline"], summary["augmented"]
    bootstrap = summary["bootstrap_delta_ic"]
    ci = f"[{bootstrap['ci_lower']:.4f}, {bootstrap['ci_upper']:.4f}]"
    return (
        "| Metric | Baseline | Augmented | Delta | 95% CI |\n"
        "|---|---|---|---|---|\n"
        f"| IC (Spearman) | {baseline['ic']:.4f} | {augmented['ic']:.4f} | "
        f"{summary['delta_ic']:.4f} | {ci} |\n"
        f"| AUC | {baseline['auc']:.4f} | {augmented['auc']:.4f} | "
        f"{augmented['auc'] - baseline['auc']:.4f} | - |\n"
        f"| Long-short Sharpe | {baseline['long_short_sharpe']:.4f} | "
        f"{augmented['long_short_sharpe']:.4f} | "
        f"{augmented['long_short_sharpe'] - baseline['long_short_sharpe']:.4f} | - |\n"
    )


def _format_shap_section(summary: dict) -> str:
    shap_rows = summary.get("shap_importance")
    if not shap_rows:
        return "SHAP analysis unavailable for this run (no persisted model found)."
    top_features = ", ".join(
        f"{row['feature']} ({row['mean_abs_shap']:.4f})" for row in shap_rows[:5]
    )
    return f"Top features by mean |SHAP|: {top_features}"


def _conclusion(summary: dict) -> str:
    if summary["bootstrap_delta_ic"]["significant"]:
        return (
            "Delta IC's 95% CI excludes 0 — the augmented model's improvement "
            "appears statistically significant, not noise."
        )
    return (
        "Delta IC's 95% CI includes 0 — no statistically significant evidence "
        "that LLM features improve on the baseline in this run."
    )


def run_phase7(cfg: AppConfig, phase6_run_id: str) -> Path:
    summary = _load_run_json(cfg.paths.runs_dir, phase6_run_id, "evaluation_summary.json")
    phase5_run_id = summary["phase5_run_id"]
    phase5_config = _load_run_json(cfg.paths.runs_dir, phase5_run_id, "config.json")

    template = Path("reports/research_note.md").read_text(encoding="utf-8")
    filled = template
    filled = filled.replace("`<runs/{run_id}>`", f"`{phase6_run_id}`")
    filled = filled.replace(
        "`<N tickers, from config.yaml universe.tickers>`, `<N quarters>` trailing quarters.",
        f"{len(cfg.universe.tickers)} tickers, {cfg.universe.num_quarters} trailing quarters.",
    )
    filled = filled.replace("`<N iterations>`", str(cfg.evaluation.bootstrap_iterations))
    filled = filled.replace(
        "`<N>` (warn threshold: `evaluation.min_events_warning_threshold`)",
        f"{phase5_config['extra']['num_events']} "
        f"(warn threshold: {cfg.evaluation.min_events_warning_threshold})",
    )
    filled = filled.replace(
        "| IC (Spearman) | | | | |\n| AUC | | | | |\n| Long-short Sharpe | | | | |",
        _format_results_table(summary).strip(),
    )
    filled = filled.replace(
        "`<fill in from src/evaluation/shap_analysis.py output>`", _format_shap_section(summary)
    )
    robust_significant = summary["robustness_bootstrap_delta_ic"]["significant"]
    filled = filled.replace(
        "`<does the conclusion hold?>`",
        f"{summary['num_events_excluded_as_outliers']} events excluded; "
        f"{'still' if robust_significant else 'no longer'} significant.",
    )
    conclusion_placeholder = (
        "`<statistically significant / not significant, based on whether the "
        "CI on Delta IC excludes 0>`"
    )
    filled = filled.replace(conclusion_placeholder, _conclusion(summary))

    out_path = Path("reports") / f"research_note_{phase6_run_id}.md"
    out_path.write_text(filled, encoding="utf-8")
    logger.info(f"Phase 7 report written to {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--phase6-run-id", required=True, help="run_id produced by Phase 6")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_path = run_phase7(cfg, args.phase6_run_id)
    logger.info(f"Phase 7 complete: {out_path}")


if __name__ == "__main__":
    main()
