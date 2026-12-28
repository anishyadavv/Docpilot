"""Application configuration loaded from environment variables or .env."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ENV_FILES = (
    REPO_ROOT / "apps" / ".env",
    REPO_ROOT / ".env",
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=[str(p) for p in DEFAULT_ENV_FILES if p.exists()],
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "DocPilot RAG API"
    environment: str = "local"

    # LLM config: "gemini" (live) or "mock" (offline/CI)
    llm_provider: str = "gemini"
    gemini_api_key: str = ""
    gemini_model_id: str = "gemini-3.5-flash-lite"
    gemini_strong_model_id: str = "gemini-3.5-flash-lite"

    db_path: Path = Field(default=REPO_ROOT / "data" / "runtime" / "docpilot.db")
    min_retrieval_score: float = 0.12
    cache_ttl_seconds: int = 300
    semantic_cache_threshold: float = 0.94


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
