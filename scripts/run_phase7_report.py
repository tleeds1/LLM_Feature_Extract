"""Phase 7 CLI: render the Phase 6 evaluation summary into a filled research
note under reports/, using reports/research_note.md as the fixed narrative
template (hypothesis, method, limitations don't change per run).

Usage: python scripts/run_phase7_report.py --phase6-run-id <run_id> [--config config/config.yaml]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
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


def _find_latest_run(runs_dir: Path, prefix: str) -> dict:
    """Return the config.json payload of the most recent run for a phase.

    There is no explicit run-id lineage recorded between phases (phase5's
    config.json doesn't record which phase4 run produced its inputs, and so
    on back to phase1), so this assumes the pipeline was last run end-to-end
    sequentially — true for how this project is actually operated, but a
    real lineage chain would be needed if phases were ever run out of order.
    """
    run_dirs = sorted(p.name for p in Path(runs_dir).iterdir() if p.name.startswith(f"{prefix}_"))
    if not run_dirs:
        raise FileNotFoundError(f"No {prefix} run found under {runs_dir}")
    return _load_run_json(runs_dir, run_dirs[-1], "config.json")


def _format_results_table(summary: dict) -> str:
    baseline, augmented = summary["baseline"], summary["augmented"]
    bootstrap = summary["bootstrap_delta_ic"]
    ci = f"[{bootstrap['ci_lower']:.4f}, {bootstrap['ci_upper']:.4f}]"
    return (
        "| Metric | Baseline | Augmented | Delta | 95% CI |\n"
        "|---|---|---|---|---|\n"
        f"| IC (Spearman, cross-sectional) | {baseline['ic']:.4f} | {augmented['ic']:.4f} | "
        f"{summary['delta_ic']:.4f} | {ci} |\n"
        f"| AUC | {baseline['auc']:.4f} | {augmented['auc']:.4f} | "
        f"{augmented['auc'] - baseline['auc']:.4f} | - |\n"
        f"| Long-short Sharpe (gross) | {baseline['long_short_sharpe_gross']:.4f} | "
        f"{augmented['long_short_sharpe_gross']:.4f} | "
        f"{augmented['long_short_sharpe_gross'] - baseline['long_short_sharpe_gross']:.4f} | - |\n"
        f"| Long-short Sharpe (net of costs) | {baseline['long_short_sharpe_net']:.4f} | "
        f"{augmented['long_short_sharpe_net']:.4f} | "
        f"{augmented['long_short_sharpe_net'] - baseline['long_short_sharpe_net']:.4f} | - |\n"
    )


def _power_text(summary: dict) -> str:
    bootstrap = summary["bootstrap_delta_ic"]
    mde = bootstrap["minimum_detectable_effect"]
    observed = abs(summary["delta_ic"])
    if observed >= mde:
        verdict = (
            "a real effect of this size should have been detectable — the null result "
            "is not simply an underpowered test"
        )
    else:
        verdict = (
            "this sample lacks the power to rule out a real effect of this size; the "
            "null result may reflect low power as much as a true zero effect"
        )
    return (
        f"Minimum detectable |Delta IC|={mde:.4f}; observed |Delta IC|={observed:.4f} — "
        f"{verdict}."
    )


def _format_shap_section(summary: dict) -> str:
    shap_rows = summary.get("shap_importance")
    if not shap_rows:
        return "SHAP analysis unavailable for this run (no persisted model found)."
    top_features = ", ".join(
        f"{row['feature']} ({row['mean_abs_shap']:.4f})" for row in shap_rows[:5]
    )
    return f"Top features by mean |SHAP|: {top_features}"


def _format_data_section(runs_dir: Path) -> dict[str, str]:
    phase1 = _find_latest_run(runs_dir, "phase1")
    phase2 = _find_latest_run(runs_dir, "phase2")
    phase4 = _find_latest_run(runs_dir, "phase4")
    passed = len(phase1["extra"]["passed_tickers"])
    total_tickers = phase1["extra"]["total_tickers"]
    return {
        "price_coverage": f"{passed}/{total_tickers} tickers passed ({passed / total_tickers:.1%})",
        "transcript_parse_rate": f"{phase2['extra']['success_fraction']:.1%}",
        "llm_extraction_rate": f"{phase4['extra']['success_fraction']:.1%}",
    }


def _robustness_text(summary: dict) -> str:
    original_significant = summary["bootstrap_delta_ic"]["significant"]
    robust_significant = summary["robustness_bootstrap_delta_ic"]["significant"]
    if original_significant and robust_significant:
        verdict = "still significant"
    elif original_significant and not robust_significant:
        verdict = "no longer significant"
    elif not original_significant and robust_significant:
        verdict = "now significant (was not significant in the primary run)"
    else:
        verdict = "still not significant"
    return f"{summary['num_events_excluded_as_outliers']} events excluded; {verdict}."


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
    filled = filled.replace("`<YYYY-MM-DD>`", datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    filled = filled.replace(
        "`<config/prompts/v1.yaml>`", f"`config/prompts/{cfg.llm.prompt_version}.yaml`"
    )
    filled = filled.replace(
        "`<N tickers, from config.yaml universe.tickers>`, `<N quarters>` trailing quarters.",
        f"{len(cfg.universe.tickers)} tickers, {cfg.universe.num_quarters} trailing quarters.",
    )
    filled = filled.replace("`<N iterations>`", str(cfg.evaluation.bootstrap_iterations))
    filled = filled.replace("`<N tickers>`", str(len(cfg.universe.tickers)))
    filled = filled.replace("`<N quarters>` quarters", f"{cfg.universe.num_quarters} quarters")
    data_section = _format_data_section(cfg.paths.runs_dir)
    filled = filled.replace(
        "`<X/Y tickers passed Phase 1 DoD (>=90%)>`", data_section["price_coverage"]
    )
    filled = filled.replace("`<X% of Phase 2 DoD (>=80%)>`", data_section["transcript_parse_rate"])
    filled = filled.replace("`<X% of Phase 4 DoD (>=95%)>`", data_section["llm_extraction_rate"])
    filled = filled.replace(
        "`<N>` (warn threshold: `evaluation.min_events_warning_threshold`)",
        f"{phase5_config['extra']['num_events']} "
        f"(warn threshold: {cfg.evaluation.min_events_warning_threshold})",
    )
    filled = filled.replace(
        "| Metric | Baseline | Augmented | Delta | 95% CI |\n"
        "|---|---|---|---|---|\n"
        "| IC (Spearman, cross-sectional) | | | | |\n"
        "| AUC | | | | |\n"
        "| Long-short Sharpe (gross) | | | | |\n"
        "| Long-short Sharpe (net of costs) | | | | |",
        _format_results_table(summary).strip(),
    )
    filled = filled.replace(
        "`<fill in from src/evaluation/shap_analysis.py output>`", _format_shap_section(summary)
    )
    filled = filled.replace("`<does the conclusion hold?>`", _robustness_text(summary))
    filled = filled.replace(
        "`<minimum detectable Delta IC at this run's sample size, vs. the observed effect>`",
        _power_text(summary),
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
