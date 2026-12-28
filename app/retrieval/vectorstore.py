"""The pgvector store: the same Postgres instance that holds the conversation checkpoints."""

from functools import lru_cache

from langchain_core.vectorstores import VectorStore
from langchain_postgres import PGVector

from app.config import get_settings
from app.llm import get_embeddings


@lru_cache
def get_vectorstore() -> VectorStore:
    settings = get_settings()
    return PGVector(
        embeddings=get_embeddings(),
        collection_name=settings.vector_collection,
        connection=settings.postgres_dsn,
        use_jsonb=True,
    )
