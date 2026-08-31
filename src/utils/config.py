"""Typed application config loaded from config/config.yaml.

Every phase script must obtain its parameters through `load_config()` — no phase
module should hardcode a value that belongs in config.yaml.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, model_validator

DEFAULT_CONFIG_PATH = Path("config/config.yaml")


class UniverseConfig(BaseModel):
    tickers: list[str]
    num_quarters: int = Field(gt=0)


class PathsConfig(BaseModel):
    raw_dir: Path
    processed_dir: Path
    runs_dir: Path
    reports_dir: Path


class DataCollectionConfig(BaseModel):
    price_history_buffer_days: int = Field(gt=0)
    max_missing_pct: float = Field(ge=0.0, le=1.0)
    max_retries: int = Field(ge=0)
    backoff_base_seconds: float = Field(gt=0)


class TranscriptsConfig(BaseModel):
    source_priority: list[str]
    static_dataset_path: Path
    qa_heading_markers: list[str]
    max_retries: int = Field(ge=0)
    backoff_base_seconds: float = Field(gt=0)
    request_timeout_seconds: float = Field(gt=0)


class AnthropicPricingConfig(BaseModel):
    cost_per_1k_input_tokens_usd: float = Field(ge=0)
    cost_per_1k_output_tokens_usd: float = Field(ge=0)


class TierLimits(BaseModel):
    requests_per_minute: int = Field(gt=0)
    tokens_per_minute: int = Field(gt=0)
    requests_per_day: int = Field(gt=0)


class GeminiPaidTierConfig(TierLimits):
    cost_per_1k_input_tokens_usd: float = Field(ge=0)
    cost_per_1k_output_tokens_usd: float = Field(ge=0)


class LLMConfig(BaseModel):
    provider: Literal["anthropic", "gemini"] = "anthropic"
    provider_model: str
    # Only meaningful when provider == "gemini": selects which rate-limit/pricing
    # block below applies, and whether Phase 4 requires a paid-cost confirmation.
    tier: Literal["free", "paid"] = "free"
    temperature: float = Field(ge=0.0, le=1.0)
    self_consistency_n: int = Field(gt=0)
    prompt_version: str
    max_retries: int = Field(ge=0)
    backoff_base_seconds: float = Field(gt=0)
    max_output_tokens: int = Field(gt=0)
    est_input_tokens_per_call: int = Field(gt=0)
    est_output_tokens_per_call: int = Field(gt=0)
    anthropic_pricing: AnthropicPricingConfig | None = None
    gemini_free_tier: TierLimits | None = None
    gemini_paid_tier: GeminiPaidTierConfig | None = None
    # Override for an internal gateway that mimics the Gemini Developer API's
    # REST shape (same /models/{model}:generateContent path and X-goog-api-key
    # header) at a different host. None (default) uses Google's own endpoint.
    gemini_api_base: str | None = None

    @model_validator(mode="after")
    def _require_active_provider_block(self) -> LLMConfig:
        """Fail fast at config-load time if the block needed for the selected
        provider/tier is missing, rather than surfacing a confusing None
        attribute error deep inside a Phase 4 run.
        """
        if self.provider == "anthropic" and self.anthropic_pricing is None:
            raise ValueError("llm.anthropic_pricing is required when llm.provider == 'anthropic'")
        if self.provider == "gemini" and self.tier == "free" and self.gemini_free_tier is None:
            raise ValueError("llm.gemini_free_tier is required when llm.tier == 'free'")
        if self.provider == "gemini" and self.tier == "paid" and self.gemini_paid_tier is None:
            raise ValueError("llm.gemini_paid_tier is required when llm.tier == 'paid'")
        return self


class FeaturesPriceConfig(BaseModel):
    momentum_windows_days: list[int]
    volatility_window_days: int = Field(gt=0)
    volume_zscore_window_days: int = Field(gt=0)
    forward_return_windows_days: list[int]


class ModelConfig(BaseModel):
    seed: int
    min_train_quarters: int = Field(gt=0)
    embargo_days: int = Field(ge=0)
    xgboost_param_grid: dict[str, list]
    ridge_param_grid: dict[str, list]
    cv_splits: int = Field(gt=1)


class EvaluationConfig(BaseModel):
    bootstrap_iterations: int = Field(gt=0)
    outlier_std_threshold: float = Field(gt=0)
    min_events_warning_threshold: int = Field(gt=0)
    long_short_quintile: float = Field(gt=0, le=0.5)
    transaction_cost_bps: float = Field(ge=0)
    power_target: float = Field(gt=0, lt=1)


class AppConfig(BaseModel):
    universe: UniverseConfig
    paths: PathsConfig
    data_collection: DataCollectionConfig
    transcripts: TranscriptsConfig
    llm: LLMConfig
    features_price: FeaturesPriceConfig
    model: ModelConfig
    evaluation: EvaluationConfig


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Load and validate config.yaml into an AppConfig.

    Also loads .env into the process environment (if present) so API keys
    like GEMINI_API_KEY/ANTHROPIC_API_KEY are available — every phase script
    calls load_config() first, so this is the one place that needs to do it.
    Never overrides a variable already set in the real environment.

    Raises FileNotFoundError if the path does not exist and pydantic.ValidationError
    if the file's contents don't match the expected schema.
    """
    load_dotenv()
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return AppConfig.model_validate(raw)
