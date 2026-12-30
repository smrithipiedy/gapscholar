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

    # LLM provider: "groq" (default) or "gemini"
    llm_provider: str = "groq"

    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"

    # Optional Gemini configuration (larger free-tier context/TPM than Groq on-demand)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    semantic_scholar_api_key: str = ""
    openalex_api_key: str = ""
    openalex_email: str = ""  # Legacy; mailto no longer increases OpenAlex rate limits
    academic_api_rps: float = 0.9  # Safely below S2's strict 1 req/sec cumulative limit

    backend_host: str = "127.0.0.1"
    backend_port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    max_pdf_mb: int = 50
    max_paper_pages: int = 60
    cache_ttl_hours: int = 168

    @property
    def active_provider(self) -> str:
        p = (self.llm_provider or "groq").strip().lower()
        return p if p in ("groq", "gemini") else "groq"

    @property
    def active_model(self) -> str:
        return self.gemini_model if self.active_provider == "gemini" else self.groq_model

    @property
    def active_api_key_configured(self) -> bool:
        key = self.gemini_api_key if self.active_provider == "gemini" else self.groq_api_key
        k = (key or "").strip()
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
