# Research Note — LLM-Extracted Linguistic Features for Earnings-Event Alpha

_Fill this in after Phase 6 completes for a given run. One research note per run_id._

**Run ID:** `phase6_20260825T040915Z`
**Date:** `<YYYY-MM-DD>`
**Prompt version:** `<config/prompts/v1.yaml>`

## Hypothesis

Linguistic features extracted by an LLM from earnings call transcripts (guidance
specificity, hedging ratio, tone, topic flags) add predictive signal for post-earnings
returns beyond traditional price/fundamental features (momentum, realized volatility,
EPS surprise, volume z-score).

## Method

- Universe: 20 tickers, 8 trailing quarters.
- Baseline model: XGBoost (direction) + Ridge (magnitude) on price/fundamental features only.
- Augmented model: same algorithms + same walk-forward folds + same seed, baseline features
  + LLM-extracted features.
- Walk-forward evaluation only (no random split); see `src/models/walk_forward.py`.
- Statistical test: bootstrap CI (1000) on Delta IC (augmented − baseline).

## Data

- Price/earnings coverage: `<X/Y tickers passed Phase 1 DoD (>=90%)>`
- Transcript parse success rate: `<X% of Phase 2 DoD (>=80%)>`
- LLM feature extraction success rate: `<X% of Phase 4 DoD (>=95%)>`
- Total events after filtering: 111 (warn threshold: 30)

## Result

| Metric | Baseline | Augmented | Delta | 95% CI |
|---|---|---|---|---|
| Metric | Baseline | Augmented | Delta | 95% CI |
|---|---|---|---|---|
| IC (Spearman) | 0.0148 | 0.0510 | 0.0362 | [-0.2079, 0.2872] |
| AUC | 0.5063 | 0.4834 | -0.0229 | - |
| Long-short Sharpe | 0.0777 | 0.0707 | -0.0070 | - |

**SHAP top LLM features (augmented model):** Top features by mean |SHAP|: qa_section_tone_score (0.4729), qa_section_topic_cost_inflation (0.3487), prepared_remarks_hedging_ratio (0.2024), prepared_remarks_topic_macro_risk (0.1960), prepared_remarks_tone_score (0.1217)

**Robustness (excluding >3σ outlier events):** 1 events excluded; no longer significant.

**Conclusion:** Delta IC's 95% CI includes 0 — no statistically significant evidence that LLM features improve on the baseline in this run.

## Limitation

- Small universe (~20 tickers, tech-heavy) and short history (8 quarters) — results may not
  generalize to other sectors or regimes.
- LLM output has run-to-run variance (see self-consistency variance report from Phase 4);
  a single-shot extraction would be noisier than the N=3 self-consistency average used here.
- Cost/latency of self-consistency (N=3 × 2 sections × transcript count) would not scale
  cheaply to a much larger universe or higher-frequency use without further optimization.
- Transcript scraping depends on Motley Fool page structure remaining stable; the static
  dataset fallback may lag or cover a different set of names.

## Next steps

- `<e.g. expand universe once coverage is validated, test prompt v2 on the held-out dev set>`
