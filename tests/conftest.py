"""Shared fixtures: a stub chat model so tests never need a live Ollama."""

from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from app.ingestion.download import ensure_corpus


@pytest.fixture(scope="session", autouse=True)
def corpus():
    """The corpus is not in git: download it once if it is missing (skipped when present)."""
    ensure_corpus()


class StubLLM:
    """A queue of canned responses. Plain strings are wrapped as `.content` (mimics a
    normal `.invoke()` reply); anything else (e.g. a pydantic model instance) is
    returned as-is, mimicking `.with_structured_output(...).invoke()`."""

    def __init__(self, responses: list):
        self._responses = list(responses)

    def invoke(self, *_args, **_kwargs):
        value = self._responses.pop(0)
        return SimpleNamespace(content=value) if isinstance(value, str) else value

    def with_structured_output(self, _schema):
        return self


@pytest.fixture
def make_stub_llm():
    return StubLLM


@pytest.fixture
def sample_documents() -> list[Document]:
    return [
        Document(
            page_content="Lawfulness of processing\n\nProcessing shall be lawful only if...",
            metadata={"doc_id": "gdpr-article-6#0", "citation": "GDPR Art. 6", "doc_type": "article"},
        ),
        Document(
            page_content="(47) The legitimate interests of a controller...",
            metadata={"doc_id": "gdpr-recital-47#0", "citation": "GDPR Recital 47", "doc_type": "recital"},
        ),
    ]
