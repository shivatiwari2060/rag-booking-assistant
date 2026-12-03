from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All app settings. Values come from environment variables or the .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_timeout_seconds: float = 30.0
    groq_max_retries: int = 3

    database_url: str = "sqlite:///./app.db"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "documents"
    redis_url: str = "redis://localhost:6379/0"

    embedding_model: str = "all-MiniLM-L6-v2"
    top_k: int = 4
    history_limit: int = 10
    history_ttl_seconds: int = 86400
    max_upload_mb: int = 10


@lru_cache
def get_settings() -> Settings:
    return Settings()
