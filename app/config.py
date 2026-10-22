from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="BLNS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = 8000
    ollama_base_url: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen3:8b"
    embed_model: str = "bge-m3"
    chroma_dir: str = "storage/chroma"
    collection_name: str = "blns_history"
    history_db: str = "storage/history.db"      # SQLite history for /adjudicate/fastv2
    top_k: int = 5
    llm_temperature: float = 0.0
    llm_max_retries: int = 2
    api_key: str | None = None
    groq_api_key: str | None = None             # BLNS_GROQ_API_KEY; else GROQ_API_KEY (app/groq_ai.py)


@lru_cache
def get_settings() -> Settings:
    return Settings()
