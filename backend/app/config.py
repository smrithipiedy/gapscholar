"""Application settings loaded from environment variables / .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root is one directory above `backend/`
BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM provider: "groq" (default), "gemini", or "openrouter"
    llm_provider: str = "groq"

    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"

    # Dual-model routing (sticks to openai/gpt-oss-120b as primary model)
    primary_model: str = "openai/gpt-oss-120b"
    fast_model: str = "openai/gpt-oss-120b"
    primary_reasoning_effort: str = "high"
    fast_reasoning_effort: str = "default"
    max_parallel_investigators: int = 2
    max_agent_retries: int = 2

    # Optional Gemini configuration (larger free-tier context/TPM than Groq on-demand)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    # Optional OpenRouter configuration (OpenAI-compatible; e.g. NVIDIA Nemotron models)
    openrouter_api_key: str = ""
    openrouter_model: str = "nvidia/nemotron-3.5-lightning:free"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    semantic_scholar_api_key: str = ""
    openalex_api_key: str = ""
    openalex_email: str = ""  # Legacy; mailto no longer increases OpenAlex rate limits
    academic_api_rps: float = 0.9  # S2 strict cumulative limit (< 1.0 req/sec)
    openalex_rps: float = 4.0  # Separate limiter for OpenAlex
    arxiv_rps: float = 1.0  # Separate limiter for arXiv
    concurrency_limit: int = 3  # Max concurrent per-gap Defender / Novelty calls

    # Per-provider LLM RPM / TPM budgets & max output tokens (override in .env)
    gemini_rpm: int = 15  # Gemini free tier: 15 requests/minute
    gemini_tpm: int = 250000
    groq_rpm: int = 30
    groq_tpm: int = 8000  # Groq free on-demand: 8,000 tokens/minute
    openrouter_rpm: int = 20
    openrouter_tpm: int = 100000
    llm_max_output_tokens: int = 2048
    llm_timeout_seconds: float = 12.0
    max_rate_limit_wait_seconds: float = 25.0
    max_llm_calls_per_run: int = 10
    max_tokens_per_run: int = 30000
    overall_deadline_seconds: float = 120.0

    backend_host: str = "127.0.0.1"
    backend_port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    max_pdf_mb: int = 50
    max_paper_pages: int = 60
    cache_ttl_hours: int = 168

    @property
    def active_provider(self) -> str:
        p = (self.llm_provider or "groq").strip().lower()
        return p if p in ("groq", "gemini", "openrouter") else "groq"

    @property
    def active_model(self) -> str:
        if self.active_provider == "gemini":
            return self.gemini_model
        if self.active_provider == "openrouter":
            return self.openrouter_model
        return self.groq_model

    @property
    def active_api_key_configured(self) -> bool:
        key_map = {
            "gemini": self.gemini_api_key,
            "openrouter": self.openrouter_api_key,
            "groq": self.groq_api_key,
        }
        k = (key_map.get(self.active_provider) or "").strip()
        return bool(k and not k.lower().startswith("your_"))

    @property
    def reader_max_chars(self) -> int:
        # Keep Reader/Baseline fast and under Groq's 8,000 TPM free tier.
        return 24000 if self.active_provider == "gemini" else 9500

    @property
    def agent_max_chars(self) -> int:
        # Critics run 3x in parallel; ~5,000 chars keeps all 3 fast & under Groq's 8k TPM cap.
        return 16000 if self.active_provider == "gemini" else 5000

    @property
    def max_pdf_bytes(self) -> int:
        return self.max_pdf_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def cache_dir(self) -> Path:
        path = BACKEND_DIR / "data" / "cache"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def logs_dir(self) -> Path:
        path = BACKEND_DIR / "logs"
        path.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache
def get_settings() -> Settings:
    return Settings()
