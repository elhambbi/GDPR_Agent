"""Citation metrics that need no LLM judge."""


def citation_recall(expected_citations: list[str], answer_citations: list[str]) -> float | None:
    """Fraction of expected citations present in the answer's citation list."""
    if not expected_citations:
        return None
    hits = sum(1 for citation in expected_citations if citation in answer_citations)
    return hits / len(expected_citations)


def retrieval_hit(expected_citations: list[str], retrieved_citations: list[str]) -> bool | None:
    """Whether any expected citation appears in the retrieved documents' citation list."""
    if not expected_citations:
        return None
    return any(citation in retrieved_citations for citation in expected_citations)
