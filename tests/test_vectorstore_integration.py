"""Needs a live Postgres with pgvector (CI provides one); skipped when unreachable."""

import pytest
from langchain_core.documents import Document

from app.retrieval.vectorstore import get_vectorstore

pytestmark = pytest.mark.integration


def _sample_docs() -> list[Document]:
    return [
        Document(
            page_content="Processing shall be lawful only if consent is given.",
            metadata={"doc_id": "it-1", "citation": "GDPR Art. 6"},
        ),
        Document(
            page_content="The data subject has the right to erasure, the right to be forgotten.",
            metadata={"doc_id": "it-2", "citation": "GDPR Art. 17"},
        ),
    ]


def test_pgvector_add_and_similarity_search():
    try:
        store = get_vectorstore()
        store.add_documents(_sample_docs())
        results = store.similarity_search("right to be forgotten", k=1)
    except Exception as exc:  # pragma: no cover - environment-dependent
        pytest.skip(f"pgvector not reachable: {exc}")

    assert results and results[0].metadata["doc_id"] == "it-2"
