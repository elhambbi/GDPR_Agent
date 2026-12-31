"""All settings, read from the environment / .env."""

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE_BASE_DIR = REPO_ROOT / "data" / "knowledge_base" / "gdpr"
SPARSE_INDEX_PATH = REPO_ROOT / "data" / "bm25_index" / "gdpr.jsonl"
# Maximum limit accepted by the MCP search tool.
MCP_SEARCH_MAX_LIMIT = 8


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Postgres (pgvector chunks + LangGraph checkpoints)
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "gdpr_rag"
    postgres_user: str = "gdpr_rag"
    postgres_password: str = "change-me"
    vector_collection: str = "gdpr_chunks"

    # LLM (Ollama)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:1.7b"
    # Context window Ollama allocates. The model supports 32k, but each extra token costs RAM and, on
    # CPU, prompt-processing time (~50 tokens/s), so this is kept just above what a turn needs.
    num_ctx: int = 16384

    # Conversation history: summarized once it passes this many tokens, keeping the most
    # recent part verbatim. Sized so history + retrieved passages + answer fit in num_ctx.
    history_summarize_at_tokens: int = 4000
    history_keep_tokens: int = 1000

    # Embeddings / reranking
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Retrieval tuning
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieval_top_k: int = 8
    rerank_top_n: int = 4
    max_retrieval_retries: int = 2

    # Langfuse tracing: on when both keys are set
    langfuse_host: str = "https://cloud.langfuse.com"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""

    # MCP server: the agent fetches explicit "Article N" / "Recital N" through it.
    mcp_server_url: str = "http://localhost:8001/mcp"
    # Default MCP result limit; final results are capped by rerank_top_n.
    mcp_search_default_limit: int = Field(default=4, ge=1, le=MCP_SEARCH_MAX_LIMIT)
    mcp_host: str = "0.0.0.0"
    mcp_port: int = 8001
    # The first search after startup may need to download and load the embedding/reranker models.
    mcp_timeout_seconds: float = 120.0
    lookup_max_chars: int = 3000  # per provision; the local model's context is small

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def tracing_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


@lru_cache
def get_settings() -> Settings:
    environment: dict[str, str] = {}
    for field_name in Settings.model_fields:
        value = os.getenv(field_name.upper())
        if value is not None:
            environment[field_name] = value
    return Settings(**environment)
