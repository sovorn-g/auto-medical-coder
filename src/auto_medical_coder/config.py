"""Project settings, loaded from environment / .env via pydantic-settings.

Mirrors the portfolio default (see ``fhir-clinical-summarizer``): a single ``Settings`` type read
through a cached ``get_settings()``. Keep the surface small so ``llm.py`` can later be swapped for
a shared ``clinical_core`` package without touching ``rag.py`` / ``baseline.py``.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- LLM (provider-agnostic via LiteLLM) --------------------------------
    model: str = "anthropic/claude-sonnet-4-5"
    api_key: str | None = None
    llm_temperature: float = 0.0
    llm_max_tokens: int = 4000

    # --- Retrieval ----------------------------------------------------------
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_dir: str = "data/chroma"
    catalogue_path: str = "data/icd10cm_catalogue.parquet"
    collection_name: str = "icd10cm"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached singleton settings."""
    return Settings()
