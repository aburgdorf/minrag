from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration, populated from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- LiteLLM ---
    llm_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    # Base URL of the LLM/embedding API (e.g. an OpenAI-compatible endpoint
    # or a LiteLLM proxy). Maps to litellm's `api_base`.
    llm_host: str | None = None
    api_key: str | None = None

    # --- Qdrant ---
    qdrant_host: str = "qdrant"
    qdrant_port: int = 6333
    qdrant_collection: str = "documents"

    # --- Retrieval ---
    # Number of chunks retrieved as context for a RAG query.
    top_k: int = 4


@lru_cache
def get_settings() -> Settings:
    return Settings()
