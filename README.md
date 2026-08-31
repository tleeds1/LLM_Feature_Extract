# LLM-Extracted Linguistic Features for Earnings-Event Alpha

Research pipeline testing whether LLM-extracted linguistic features from earnings call
transcripts add predictive alpha on top of traditional price/fundamental features. Full
spec: [doc/implementation_guideline.md](doc/implementation_guideline.md).

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; use `source .venv/bin/activate` on macOS/Linux
pip install -r requirements.txt
cp .env.example .env          # then set ANTHROPIC_API_KEY and/or GEMINI_API_KEY in .env
```

Phase 4 (LLM feature extraction) requires a valid API key for whichever provider is set in
`config.llm.provider` (`ANTHROPIC_API_KEY` or `GEMINI_API_KEY`) and network access.
Phase 1/2 require network access (Yahoo Finance, transcript scraping). Everything else
runs offline against files produced by earlier phases.

### LLM provider: Anthropic vs Gemini

`config.llm.provider` selects which SDK Phase 4 calls (`src/feature_extraction_llm/llm_client.py`
for Anthropic, `gemini_client.py` for Gemini) — self-consistency, caching, and the JSON
schema are shared code, unaffected by the provider choice. Default is `gemini` /
`gemini-2.5-flash`.

For Gemini, `config.llm.tier` switches between `free` and `paid`:

- **`tier: free`** — no cost, but hard-rate-limited by `config.llm.gemini_free_tier`
  (defaults: 10 requests/min, 250,000 tokens/min, 250 requests/day — Gemini 2.5 Flash's free
  tier). `src/utils/rate_limiter.py` blocks between calls to stay under RPM/TPM, and raises
  `DailyQuotaExhaustedError` once the day's RPD quota is used up — Phase 4 then exits with a
  clear "re-run tomorrow" message. Since `self_consistency_n=3` × 2 sections multiplies calls
  per transcript, the default config needs **~4 days** to extract features for the full
  ~160-transcript universe on the free tier alone (the dry-run printed before any call shows
  the exact number for your run). Each day's progress is cached
  (`data/processed/llm_cache/`), so re-running the script daily never repeats a completed
  extraction, and `data/processed/gemini_rate_limit_state.json` tracks today's request count
  across restarts.
- **`tier: paid`** — once you add a paid `GEMINI_API_KEY`, switch to this tier and fill in
  `config.llm.gemini_paid_tier`'s rate limits and pricing (the shipped values are
  placeholders — verify both against your actual quota and
  [ai.google.dev/gemini-api/docs/pricing](https://ai.google.dev/gemini-api/docs/pricing)
  before relying on them). Paid usage always prints a dry-run cost estimate and requires
  explicit confirmation before any call is made — same gate as Anthropic (see below).

## Running the pipeline

Each phase is a standalone script under `scripts/`, wired together by `Makefile` targets:

```bash
make phase1   # data collection: prices + earnings calendar
make phase2   # transcript scraping/parsing (fills config/transcript_urls.yaml first)
make phase3   # price-based baseline features + labels
make phase4   # LLM feature extraction (prints a cost estimate, requires --yes to proceed)
make phase5   # baseline vs augmented model training (walk-forward)
```

Every phase script prints its `run_id` and snapshots its config to
`runs/{run_id}/config.json` before doing any work (see `src/utils/run_tracker.py`) for
reproducibility. Phase 6 and 7 each consume the run_id from the phase before them, so pass
it explicitly:

```bash
make phase6 RUN=phase5_20260823T142233Z   # evaluation: IC/AUC/Sharpe, bootstrap CI, SHAP, robustness
make phase7 RUN=phase6_20260823T143011Z   # renders reports/research_note_{run_id}.md
```

Before scraping real transcripts, fill in `config/transcript_urls.yaml` with the Motley
Fool transcript URL for each `(ticker, quarter)` you want — Motley Fool has no predictable
URL pattern per ticker/quarter (the real URL embeds the exact call date, which isn't known
in advance), so this mapping is manual. Tickers/quarters missing a URL fall back to
`config.transcripts.static_dataset_path`.

### Populating the static fallback from a public dataset

```bash
python scripts/build_transcript_fallback_dataset.py
```

One-time (or refresh-whenever) utility — not one of the seven pipeline phases. It downloads
the public [`kurry/sp500_earnings_transcripts`](https://huggingface.co/datasets/kurry/sp500_earnings_transcripts)
dataset (33k+ transcripts, 685 companies, 2005–2025), filters to `config.universe.tickers`,
splits each transcript's raw text into prepared remarks / Q&A with the same parser Phase 2
uses (`src/feature_extraction_llm/transcript_parser.py`), and writes
`data/raw/transcripts_fallback/{ticker}_{quarter}.json`. Run it once before
`make phase2`; re-running only fills in gaps (existing fallback files are never overwritten).

**Coverage gap:** this and similar public datasets lag real time by months, so they will
**not** cover your most recent 1–3 quarters — those still need a real Motley Fool URL in
`config/transcript_urls.yaml`, or will show up as Phase 2 failures in
`data/processed/phase2_failures.json`. Check that file after running Phase 2 to see exactly
which `(ticker, quarter)` pairs still need a manual URL.

## Configuration

All tunable parameters live in [config/config.yaml](config/config.yaml) — ticker universe,
lookback window, LLM model/temperature/self-consistency N, model hyperparameter grids,
evaluation thresholds. No phase script should hardcode a value that belongs here. The
extraction prompt is versioned separately under `config/prompts/` (`v1.yaml` is the locked
prompt for the current run — see the "Prompt design" note in Phase 4 of the guideline: do
not edit a prompt file in place once a backtest run has referenced it, bump the version
instead).

## Safety gates baked into the pipeline

- **No look-ahead**: every feature/label row carries `as_of_date`/`event_date`, audited by
  `src/feature_engineering_price/lookahead_audit.py::audit_no_lookahead`, enforced at
  dataset-build time (`src/models/dataset_builder.py` raises on any violation).
- **Walk-forward only**: `src/models/walk_forward.py` generates rolling train/test quarter
  splits; there is no random train/test split anywhere in this codebase for time-series data.
- **Purge/embargo**: `config.model.embargo_days` (default 7) drops train events whose
  `event_date` falls within that many days of the test quarter's earliest event —
  otherwise a `fwd_return_5d` label near a quarter boundary can overlap into the test
  period. See `src/models/train.py::_split_fold_rows`.
- **Cross-sectional, block-resampled inference**: IC is averaged per calendar quarter
  rather than pooled across all events (`src/evaluation/metrics.py::cross_sectional_information_coefficient`),
  and the bootstrap resamples whole quarters, not individual events
  (`src/evaluation/bootstrap.py::bootstrap_delta_ic_ci`) — events sharing a quarter share
  a common time-window shock and aren't independent draws.
- **LLM cost gate**: `scripts/run_phase4_llm_features.py` estimates total API calls/cost
  (`transcripts × 2 sections × self_consistency_n`) and requires an explicit `--yes` flag
  before spending money — applies to Anthropic and to Gemini's paid tier
  (`src/utils/cost_estimator.py::requires_payment_confirmation`). Gemini's free tier has no
  cost, so it skips this prompt and instead shows a day-count pacing estimate.
- **Gemini rate limiting**: `src/utils/rate_limiter.py` enforces RPM/TPM within a run and a
  hard RPD stop across runs (see "LLM provider" above) — never silently exceeds the
  configured free-tier quota.
- **Small-sample gate**: phase scripts warn and require `--force` if the surviving event
  count drops below `config.evaluation.min_events_warning_threshold`.
- **LLM caching**: `src/feature_extraction_llm/cache.py` keys on
  `(ticker, quarter, section, prompt_version)` so re-running the pipeline never re-pays for
  the same extraction.

## Testing

```bash
pytest -q
```

All tests run fully offline against synthetic data and fixtures (`tests/fixtures/`) —
no network or API calls are made during `pytest`.

## Project structure

```
config/                 # config.yaml (all tunables) + prompts/ (versioned LLM prompts)
data/raw/                # immutable raw data (prices, transcripts) — not committed
data/processed/          # derived feature tables — not committed
src/data_collection/     # Phase 1: prices + earnings calendar
src/feature_extraction_llm/  # Phase 2 + 4: transcript scraping/parsing, LLM extraction (Anthropic + Gemini)
src/feature_engineering_price/  # Phase 3: price features + labels + no-look-ahead audit
src/models/              # Phase 5: walk-forward splitting, dataset building, training
src/evaluation/          # Phase 6: IC/AUC/Sharpe, bootstrap, SHAP, robustness
src/utils/                # config loading, logging, retry, rate limiting, parquet I/O, run tracking
scripts/                 # thin CLI orchestration entrypoints, one per phase
tests/                   # pytest, offline against synthetic data + tests/fixtures/
notebooks/final_analysis.ipynb  # Phase 7 visualization skeleton
reports/research_note.md        # Phase 7 report template
```

## Known limitations

- Universe is a 38-ticker, sector-diversified sample over 8 trailing quarters — still a
  small sample size (~192 usable events after coverage/label filtering), results may not
  generalize across regimes.
- LLM feature extraction has run-to-run variance; the self-consistency N=3 average reduces
  but doesn't eliminate it (see the per-field variance report Phase 4 produces).
- Motley Fool page structure can change and break the scraper; the static-dataset fallback
  exists for exactly this reason.
- This codebase was built and unit-tested in an environment without a live `ANTHROPIC_API_KEY`
  / `GEMINI_API_KEY` or verified live network access to Yahoo Finance/Motley Fool — Phase
  1/2/4 logic is complete and unit-tested against mocks/fixtures, but has not yet been run
  against live data. Run `make phase1` through `make phase4` yourself after setting up
  credentials to validate against real data before trusting Phase 5-7 results.
- Gemini free-tier rate limits and paid-tier pricing in `config.yaml` are point-in-time
  values (free-tier limits as given by the user on 2026-08-24; paid-tier numbers are
  placeholders) — verify both against Google's current published limits before relying on
  the dry-run estimates for real spend decisions.
