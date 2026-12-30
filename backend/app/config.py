"""Application settings loaded from environment variables / .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr, Field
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

    semantic_scholar_api_key: SecretStr = SecretStr("")
    groq_api_key: SecretStr = SecretStr("")
    gemini_api_key: SecretStr = SecretStr("")
    gemini_model: str = Field(default="", pattern=r"^[a-zA-Z0-9._-]*$")
    prefer_gemini: bool = False
    groq_model: str = ""
    defender_model: str = ""
    reader_model: str = ""
    critic_model: str = ""
    ranker_model: str = ""
    novelty_checker_model: str = ""
    baseline_model: str = ""

    def route(self, role: str) -> tuple[str, str]:
        field = "ranker" if role == "orchestrator" else role
        spec = getattr(self, f"{field}_model", "") if field else ""
        if self.prefer_gemini and self.gemini_model:
            return "gemini", self.gemini_model
        if spec:
            provider, sep, name = spec.partition(":")
            if not sep:
                return ("gemini" if spec.startswith("gemini-") else "groq"), spec
            if provider not in ("gemini", "groq") or not name:
                raise ValueError(f"Invalid provider configuration for {role}")
            return provider, name
        if role == "reader" and self.gemini_model:
            return "gemini", self.gemini_model
        return "groq", "qwen/qwen3.8-27b" if role == "defender" else self.active_model

    academic_api_rps: float = 0.9  # Safely below S2's strict 1 req/sec cumulative limit

    backend_host: str = "127.0.0.1"
    backend_port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    max_pdf_mb: int = 50
    max_paper_pages: int = 60
    cache_ttl_hours: int = 168

    @property
    def active_provider(self) -> str:
        return "groq"

    @property
    def active_model(self) -> str:
        return self.groq_model or "openai/gpt-oss-120b"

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
