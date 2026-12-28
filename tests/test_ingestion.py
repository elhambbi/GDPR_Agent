"""Loader/chunker tests against the real (small) GDPR corpus already in the repo -
fast and deterministic, no network calls."""

from pathlib import Path

from langchain_core.documents import Document

from app.ingestion import pipeline
from app.ingestion.chunking import chunk_documents
from app.ingestion.loaders import load_gdpr_corpus

KNOWLEDGE_BASE_DIR = Path(__file__).resolve().parent.parent / "data" / "knowledge_base" / "gdpr"


def test_load_gdpr_corpus_counts_and_metadata():
    documents = load_gdpr_corpus(KNOWLEDGE_BASE_DIR)

    assert len(documents) == 99 + 173

    article_6 = next(d for d in documents if d.metadata["doc_id"] == "gdpr-article-6")
    assert article_6.metadata["citation"] == "GDPR Art. 6"
    assert article_6.metadata["doc_type"] == "article"
    assert article_6.metadata["number"] == 6
    assert article_6.metadata["title"] == "Lawfulness of processing"
    assert "Processing shall be lawful only if" in article_6.page_content

    recital_1 = next(d for d in documents if d.metadata["doc_id"] == "gdpr-recital-1")
    assert recital_1.metadata["citation"] == "GDPR Recital 1"
    assert recital_1.metadata["doc_type"] == "recital"


def test_chunk_documents_preserves_count_and_assigns_unique_ids():
    documents = load_gdpr_corpus(KNOWLEDGE_BASE_DIR)
    chunks = chunk_documents(documents, chunk_size=800, chunk_overlap=120)

    # Chunking can only split documents further, never drop them.
    assert len(chunks) >= len(documents)

    doc_ids = [c.metadata["doc_id"] for c in chunks]
    assert len(doc_ids) == len(set(doc_ids)), "chunk doc_ids must be unique for citation/RRF matching"

    # Every chunk must still carry its citation metadata for the agent to cite it.
    assert all(c.metadata.get("citation") for c in chunks)


def test_is_up_to_date_requires_matching_sparse_file_and_indexed_rows(monkeypatch, tmp_path):
    chunks = [Document(page_content="a"), Document(page_content="b")]
    sparse_file = tmp_path / "gdpr.jsonl"
    monkeypatch.setattr(pipeline, "SPARSE_INDEX_PATH", sparse_file)
    monkeypatch.setattr(pipeline, "_indexed_row_count", lambda: 2)

    assert not pipeline.is_up_to_date(chunks)  # no sparse file yet

    sparse_file.write_text('{"doc_id": "1"}\n{"doc_id": "2"}\n', encoding="utf-8")
    assert pipeline.is_up_to_date(chunks)

    monkeypatch.setattr(pipeline, "_indexed_row_count", lambda: 0)  # e.g. after `down -v`
    assert not pipeline.is_up_to_date(chunks)
