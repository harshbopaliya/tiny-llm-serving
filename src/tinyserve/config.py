"""Server settings, overridable with SERVE_* environment variables."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SERVE_", env_file=".env", extra="ignore")

    # "distilgpt2" / "gpt2" load real weights; "tiny-random" is a 2-layer test model (no download)
    model_name: str = "distilgpt2"
    torch_threads: int = 0  # 0 = let torch decide

    # Concurrency & admission control
    max_concurrency: int = 2  # generations running at once (CPU-bound)
    max_queue: int = 8  # requests allowed to wait for a slot; beyond this -> 429
    queue_timeout_s: float = 10.0  # max wait for a slot -> 503

    # Per-request budgets
    max_prompt_tokens: int = 512  # longer prompts -> 413
    max_new_tokens_cap: int = 256  # requested max_new_tokens is clamped to this
    default_max_new_tokens: int = 64
    request_timeout_s: float = 30.0  # wall-clock budget; generation stops with finish_reason=timeout
