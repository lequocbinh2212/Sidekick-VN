"""Central settings, read from environment variables and `.env` (see `.env.example`)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Chat model (any OpenAI-compatible endpoint)
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = ""
    llm_temperature: float = 0.0
    llm_timeout_s: float = 60.0
    structured_output_mode: Literal["json_schema", "json_object", "prompt"] = "json_schema"

    # Embeddings
    embedding_provider: Literal["none", "openai", "local", "hash"] = "none"
    embedding_model: str = ""
    embedding_base_url: str = ""
    embedding_api_key: str = ""

    # Retrieval
    retrieval_mode: Literal["hybrid", "bm25", "dense"] = "hybrid"
    retrieval_top_k: int = 5
    retrieval_candidates: int = 20
    rrf_k: int = 60
    bm25_accent_free_shadow: bool = True
    qdrant_url: str = ""
    qdrant_path: str = ".qdrant"
    qdrant_collection: str = "help_center_v1"

    # Agent state
    checkpointer: Literal["memory", "postgres"] = "memory"
    postgres_uri: str = "postgresql://sidekick:sidekick@localhost:5432/sidekick?sslmode=disable"
    max_tool_steps: int = 6
    history_turns: int = 6

    # Mock wallet
    wallet_db_path: str = ".data/wallet.db"
    approval_secret: str = "dev-only-secret-change-me"

    # Paths
    corpus_dir: str = "data/corpus"
    index_dir: str = ".data/index"
    prompts_dir: str = "prompts"

    log_level: str = "INFO"

    @property
    def chunks_path(self) -> Path:
        return Path(self.index_dir) / "chunks.jsonl"

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_api_key and self.llm_model and self.llm_api_key != "replace-me")


@lru_cache
def get_settings() -> Settings:
    return Settings()
