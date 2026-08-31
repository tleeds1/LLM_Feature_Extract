# Research Note — LLM-Extracted Linguistic Features for Earnings-Event Alpha

_Fill this in after Phase 6 completes for a given run. One research note per run_id._

**Run ID:** `<runs/{run_id}>`
**Date:** `<YYYY-MM-DD>`
**Prompt version:** `<config/prompts/v1.yaml>`

## Hypothesis

Linguistic features extracted by an LLM from earnings call transcripts (guidance
specificity, hedging ratio, tone, topic flags) add predictive signal for post-earnings
returns beyond traditional price/fundamental features (momentum, realized volatility,
EPS surprise, volume z-score).

## Method

- Universe: `<N tickers, from config.yaml universe.tickers>`, `<N quarters>` trailing quarters.
- Baseline model: XGBoost (direction) + Ridge (magnitude) on price/fundamental features only.
- Augmented model: same algorithms + same walk-forward folds + same seed, baseline features
  + LLM-extracted features.
- Walk-forward evaluation only (no random split); see `src/models/walk_forward.py`.
- Statistical test: bootstrap CI (`<N iterations>`) on Delta IC (augmented − baseline).

## Data

- Price/earnings coverage: `<X/Y tickers passed Phase 1 DoD (>=90%)>`
- Transcript parse success rate: `<X% of Phase 2 DoD (>=80%)>`
- LLM feature extraction success rate: `<X% of Phase 4 DoD (>=95%)>`
- Total events after filtering: `<N>` (warn threshold: `evaluation.min_events_warning_threshold`)

## Result

| Metric | Baseline | Augmented | Delta | 95% CI |
|---|---|---|---|---|
| IC (Spearman, cross-sectional) | | | | |
| AUC | | | | |
| Long-short Sharpe (gross) | | | | |
| Long-short Sharpe (net of costs) | | | | |

**SHAP top LLM features (augmented model):** `<fill in from src/evaluation/shap_analysis.py output>`

**Robustness (excluding >3σ outlier events):** `<does the conclusion hold?>`

**Statistical power:** `<minimum detectable Delta IC at this run's sample size, vs. the observed effect>`

**Conclusion:** `<statistically significant / not significant, based on whether the CI on Delta IC excludes 0>`

## Limitation

- Small universe (`<N tickers>`) and short history (`<N quarters>` quarters) — results may not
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
