"""Centralized configuration.

All environment variables are read here once, validated by Pydantic, and
exposed as a typed :class:`Settings` object. The rest of the codebase imports
:func:`get_settings` instead of touching :mod:`os.environ` directly.

Why pydantic-settings:
    - Type coercion (booleans, ints) for free
    - Defaults visible in one place
    - Validation errors surface at startup, not deep inside a request
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Repo root: src/banking_rag/config.py → parent.parent.parent
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """All runtime configuration. Env-var names are case-insensitive."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Neo4j ----------------------------------------------------------------
    neo4j_uri:      str = "bolt://localhost:7687"
    neo4j_user:     str = "neo4j"
    neo4j_password: str = "koby1234"

    # --- Anthropic ------------------------------------------------------------
    anthropic_api_key: str | None = None
    anthropic_model:   str = "claude-haiku-4-5-20251001"

    # --- JWT auth -------------------------------------------------------------
    # NOTE: the default secret is for local dev only. ≥32 bytes per RFC 7518.
    # Replace with a real high-entropy secret in any non-dev environment.
    jwt_secret:              str  = "dev-only-secret-please-change-for-production-use"
    jwt_algorithm:           str  = "HS256"
    jwt_verify:              bool = True
    jwt_default_ttl_seconds: int  = 3600

    # --- Logging --------------------------------------------------------------
    log_level: str = "INFO"
    app_name:  str = "banking-graph-rag"
    app_env:   str = "dev"

    # --- API + UI -------------------------------------------------------------
    api_backend_url: str = "http://localhost:8000"

    # --- Paths ----------------------------------------------------------------
    data_dir: Path = PROJECT_ROOT / "data"


@lru_cache
def get_settings() -> Settings:
    """Cached so the .env is only read once per process."""
    return Settings()
