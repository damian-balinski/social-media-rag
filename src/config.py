from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    groq_api_key: str
    groq_model: str = "llama-3.3-70b-versatile"
    groq_temperature: float = 0.2
    groq_max_tokens: int = 1024

    data_path: Path = Path("./data/posts.json")
    db_path: Path = Path("./db/posts.db")
    chroma_path: Path = Path("./db/chroma")

    top_k: int = 20
    rrf_k: int = 60
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_collection: str = "posts"

    fallback_expand_search: bool = True
    max_fallback_attempts: int = 2

    max_history_turns: int = 6

    api_host: str = "0.0.0.0"
    api_port: int = 8000

    log_level: str = "INFO"
    data_quality_log: Path = Path("./db/data_quality.log")


settings = Settings()
