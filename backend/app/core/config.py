from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Anchor for resolving relative data paths: config.py lives at
# backend/app/core/, so parents[2] is backend/ regardless of launch dir.
BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings loaded from environment / .env file.

    Pydantic-settings v2 reads from the environment first, then falls back to
    the values in the `.env` file. Override any of these in production by
    exporting real environment variables.
    """

    model_config = SettingsConfigDict(
        # Anchored to backend/ so the file is found regardless of launch dir.
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- General ---
    PROJECT_NAME: str = "rag"
    ENVIRONMENT: Literal["local", "staging", "production"] = "local"
    API_V1_PREFIX: str = "/api/v1"
    DEBUG: bool = True

    # --- Data locations ---
    # Relative values are resolved against backend/ (see BACKEND_ROOT), so
    # the defaults point at the repo-level data/ dir next to backend/.
    CHROMA_DB_PATH: str = "../data/chroma"
    UPLOAD_DIR: str = "../data/uploads"

    # --- CORS ---
    # Comma-separated list, e.g. "http://localhost:3000,http://localhost:5173"
    BACKEND_CORS_ORIGINS: str = ""

    # --- Langfuse tracing (Layer C) ---
    # Empty keys → tracing is never initialized and the SDK no-ops.
    LANGFUSE_PUBLIC_KEY: str = ""
    LANGFUSE_SECRET_KEY: str = ""
    LANGFUSE_BASE_URL: str = "https://us.cloud.langfuse.com"

    @computed_field
    @property
    def cors_origins(self) -> list[str]:
        if not self.BACKEND_CORS_ORIGINS:
            return []
        return [o.strip() for o in self.BACKEND_CORS_ORIGINS.split(",") if o.strip()]

    @property
    def chroma_path(self) -> Path:
        return (BACKEND_ROOT / self.CHROMA_DB_PATH).resolve()

    @property
    def upload_path(self) -> Path:
        return (BACKEND_ROOT / self.UPLOAD_DIR).resolve()


@lru_cache
def get_settings() -> Settings:
    """Cached settings accessor so the .env file is parsed only once."""
    return Settings()


settings = get_settings()
