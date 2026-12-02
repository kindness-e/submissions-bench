"""Runtime settings, loaded from environment variables (and an optional `.env` file)."""

from __future__ import annotations

import datetime as dt
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# The only place the default model ID lives; override with SB_MODEL.
DEFAULT_MODEL = "gemini-3.8-flash"


class Settings(BaseSettings):
    """All tunables for the pipeline. Env vars use the `SB_` prefix unless noted."""

    model_config = SettingsConfigDict(
        env_prefix="SB_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- LLM ---
    gemini_api_key: SecretStr | None = Field(default=None, validation_alias="GEMINI_API_KEY")
    model: str = DEFAULT_MODEL
    temperature: float = 0.0
    thinking_level: str | None = None  # e.g. "low"; None = model default
    max_concurrency: int = 4

    # --- Free-tier limits (requests/min, tokens/min, requests/day) ---
    rpm: int = 8
    tpm: int = 200_000
    rpd: int = 200
    max_attempts: int = 5
    backoff_base_s: float = 2.0
    backoff_max_s: float = 60.0
    output_token_allowance: int = 3_000  # reserved per request when planning TPM usage
    chars_per_token: float = 4.0  # cheap token estimate for planning

    # --- Paid-tier rates used only for the "would cost" estimate (GBP per 1M tokens) ---
    input_cost_per_mtok_gbp: float = 0.40
    output_cost_per_mtok_gbp: float = 2.40

    # --- Paths ---
    data_dir: Path = Path("data/synthetic")
    cache_dir: Path = Path("data/cache")
    results_dir: Path = Path("results")

    # --- Generation ---
    reference_date: dt.date = dt.date(2026, 1, 5)

    # --- Evaluation ---
    money_rel_tol: float = 0.005
    fuzzy_threshold: float = 0.9
    match_threshold: float = 0.5


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings (read once)."""
    return Settings()
