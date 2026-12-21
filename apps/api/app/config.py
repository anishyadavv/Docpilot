from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# config.py -> app -> api -> apps -> docpilot (REPO_ROOT)
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ENV_FILES = (
    REPO_ROOT / "apps" / ".env",
    REPO_ROOT / ".env",
)


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=[str(p) for p in DEFAULT_ENV_FILES if p.exists()],
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "DocPilot API"
    environment: str = "local"

    # Swap between "gemini" (local), "mock" (tests/CI), or "bedrock" (AWS)
    llm_provider: str = "gemini"
    gemini_api_key: str = ""
    gemini_model_id: str = "gemini-3.5-flash-lite"
    gemini_strong_model_id: str = "gemini-3.5-flash-lite"

    # AWS Bedrock parity settings (used when llm_provider="bedrock")
    aws_region: str = "ap-south-1"
    bedrock_fast_model_id: str = "anthropic.claude-3-5-haiku-20241022-v1:0"
    bedrock_strong_model_id: str = "anthropic.claude-3-5-sonnet-20241022-v2:0"

    # Local zero-AWS SQLite database path
    db_path: Path = Field(default=REPO_ROOT / "data" / "runtime" / "docpilot.db")

    # RAG, cache, agent, & safety defaults
    default_tenant_id: str = "default"
    min_retrieval_score: float = 0.12
    cache_ttl_seconds: int = 300
    semantic_cache_threshold: float = 0.94
    max_agent_steps: int = 6
    tool_timeout_seconds: float = 5.0


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance (can be overridden in FastAPI tests)."""
    return Settings()
