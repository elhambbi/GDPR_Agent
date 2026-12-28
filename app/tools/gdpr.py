"""GDPR lookup functions behind the MCP server's tools."""

import re
from typing import Literal

from app.config import KNOWLEDGE_BASE_DIR
from app.ingestion.loaders import parse_file

ProvisionKind = Literal["article", "recital"]

_REFERENCE_RE = re.compile(r"\b(art(?:icle)?s?|recitals?)\.?\s*(\d{1,3})\b", re.IGNORECASE)


def extract_references(text: str) -> list[tuple[ProvisionKind, int]]:
    """"Article 17" / "Recital 47" mentions in a question, in order, without duplicates."""
    seen: list[tuple[ProvisionKind, int]] = []
    for label, number in _REFERENCE_RE.findall(text):
        kind: ProvisionKind = "recital" if label.lower().startswith("rec") else "article"
        reference = (kind, int(number))
        if reference not in seen:
            seen.append(reference)
    return seen


def get_provision(kind: ProvisionKind, number: int) -> dict | None:
    """One article or recital with its metadata, or None if it doesn't exist."""
    filename = f"art-{number}.txt" if kind == "article" else f"recital-{number}.txt"
    path = KNOWLEDGE_BASE_DIR / f"{kind}s" / filename
    if not path.is_file():
        return None
    document = parse_file(path)
    return {**document.metadata, "text": document.page_content}


def search_provisions(query: str, k: int = 4) -> list[dict]:
    # Lazy import: loads the embedding model, which exact lookups never need.
    from app.retrieval.hybrid import hybrid_retrieve

    return [{**doc.metadata, "text": doc.page_content} for doc in hybrid_retrieve(query)[:k]]
