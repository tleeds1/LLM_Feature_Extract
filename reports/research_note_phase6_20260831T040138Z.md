# Research Note — LLM-Extracted Linguistic Features for Earnings-Event Alpha

_Fill this in after Phase 6 completes for a given run. One research note per run_id._

**Run ID:** `phase6_20260831T040138Z`
**Date:** 2026-08-31
**Prompt version:** `config/prompts/v1.yaml`

## Hypothesis

Linguistic features extracted by an LLM from earnings call transcripts (guidance
specificity, hedging ratio, tone, topic flags) add predictive signal for post-earnings
returns beyond traditional price/fundamental features (momentum, realized volatility,
EPS surprise, volume z-score).

## Method

- Universe: 38 tickers, 8 trailing quarters.
- Baseline model: XGBoost (direction) + Ridge (magnitude) on price/fundamental features only.
- Augmented model: same algorithms + same walk-forward folds + same seed, baseline features
  + LLM-extracted features.
- Walk-forward evaluation only (no random split); see `src/models/walk_forward.py`.
- Statistical test: bootstrap CI (1000) on Delta IC (augmented − baseline).

## Data

- Price/earnings coverage: 38/38 tickers passed (100.0%)
- Transcript parse success rate: 63.5%
- LLM feature extraction success rate: 100.0%
- Total events after filtering: 192 (warn threshold: 30)

## Result

| Metric | Baseline | Augmented | Delta | 95% CI |
|---|---|---|---|---|
| IC (Spearman, cross-sectional) | 0.0181 | 0.0062 | -0.0118 | [-0.1234, 0.0790] |
| AUC | 0.5114 | 0.5495 | 0.0380 | - |
| Long-short Sharpe (gross) | 0.0266 | 0.0457 | 0.0191 | - |
| Long-short Sharpe (net of costs) | 0.0091 | 0.0242 | 0.0151 | - |

**SHAP top LLM features (augmented model):** Top features by mean |SHAP|: qa_section_tone_score (0.2656), realized_vol_20d (0.1935), qa_section_topic_cost_inflation (0.1776), momentum_5d (0.1712), prepared_remarks_topic_macro_risk (0.1341)

**Robustness (excluding >3σ outlier events):** 2 events excluded; still not significant.

**Statistical power:** Minimum detectable |Delta IC|=0.1442; observed |Delta IC|=0.0118 — this sample lacks the power to rule out a real effect of this size; the null result may reflect low power as much as a true zero effect.

**Conclusion:** Delta IC's 95% CI includes 0 — no statistically significant evidence that LLM features improve on the baseline in this run.

## Limitation

- Small universe (38) and short history (8 quarters) — results may not
  generalize to other sectors or regimes.
- LLM output has run-to-run variance (see self-consistency variance report from Phase 4);
  a single-shot extraction would be noisier than the N=3 self-consistency average used here.
- Cost/latency of self-consistency (N=3 × 2 sections × transcript count) would not scale
  cheaply to a much larger universe or higher-frequency use without further optimization.
- Transcript scraping depends on Motley Fool page structure remaining stable; the static
  dataset fallback may lag or cover a different set of names.
- Net-of-cost Sharpe assumes a flat `evaluation.transaction_cost_bps` round-trip cost per
  position; it does not model market impact, size-dependent slippage, or the atypical
  liquidity conditions right around an earnings announcement.

## Next steps

- `<e.g. expand universe once coverage is validated, test prompt v2 on the held-out dev set>`
