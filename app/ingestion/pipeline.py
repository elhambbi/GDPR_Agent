"""Ingestion: download the corpus if needed, chunk it, index it into pgvector and write the BM25 snapshot.

Run with `python -m app.ingestion.pipeline [--force]`; it does nothing if the corpus is
already indexed (it runs on every `docker compose up`)."""

import sys
import uuid

import psycopg
from langchain_core.documents import Document

from app.config import KNOWLEDGE_BASE_DIR, SPARSE_INDEX_PATH, get_settings
from app.ingestion.chunking import chunk_documents
from app.ingestion.download import ensure_corpus
from app.ingestion.loaders import load_gdpr_corpus
from app.retrieval.sparse import SparseIndex
from app.retrieval.vectorstore import get_vectorstore

# Fixed namespace: the same doc_id always maps to the same row id, so re-ingesting is idempotent.
_ID_NAMESPACE = uuid.UUID("c3cf4b3a-5b21-4a2f-9e60-2f6a0f2a6b4e")


def build_chunks() -> list[Document]:
    ensure_corpus()
    return chunk_documents(load_gdpr_corpus(KNOWLEDGE_BASE_DIR))


def _indexed_row_count() -> int:
    settings = get_settings()
    query = (
        "SELECT count(*) FROM langchain_pg_embedding e "
        "JOIN langchain_pg_collection c ON e.collection_id = c.uuid WHERE c.name = %s"
    )
    try:
        with psycopg.connect(settings.postgres_dsn) as conn:
            return conn.execute(query, (settings.vector_collection,)).fetchone()[0]
    except psycopg.Error:  # tables don't exist yet
        return 0


def is_up_to_date(chunks: list[Document]) -> bool:
    """Both the vector store and the BM25 file already hold every chunk."""
    if not SPARSE_INDEX_PATH.exists():
        return False
    sparse_rows = len(SPARSE_INDEX_PATH.read_text(encoding="utf-8").splitlines())
    return sparse_rows == len(chunks) and _indexed_row_count() >= len(chunks)


def run_ingestion(chunks: list[Document] | None = None) -> int:
    """Returns the number of chunks indexed."""
    chunks = chunks if chunks is not None else build_chunks()

    vectorstore = get_vectorstore()
    ids = [str(uuid.uuid5(_ID_NAMESPACE, chunk.metadata["doc_id"])) for chunk in chunks]
    vectorstore.add_documents(chunks, ids=ids)

    sparse_records = [
        {"doc_id": chunk.metadata["doc_id"], "text": chunk.page_content, "metadata": chunk.metadata}
        for chunk in chunks
    ]
    SparseIndex(sparse_records).save(SPARSE_INDEX_PATH)
    return len(chunks)


if __name__ == "__main__":
    chunks = build_chunks()
    if "--force" not in sys.argv[1:] and is_up_to_date(chunks):
        print(f"Corpus already ingested ({len(chunks)} chunks); use --force to re-ingest.")
    else:
        print(f"Done. {run_ingestion(chunks)} chunks indexed.")
