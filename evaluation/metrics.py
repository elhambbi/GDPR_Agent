"""Citation metrics that need no LLM judge."""


def citation_recall(expected: list[str], actual: list[str]) -> float | None:
    """Fraction of expected citations present in the answer; None if none are expected."""
    if not expected:
        return None
    hits = sum(1 for citation in expected if citation in actual)
    return hits / len(expected)


def retrieval_hit(expected: list[str], retrieved_citations: list[str]) -> bool | None:
    """Whether any expected citation was among the retrieved documents (retrieval quality only)."""
    if not expected:
        return None
    return any(citation in retrieved_citations for citation in expected)
