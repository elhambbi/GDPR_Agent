"""Hybrid retrieval tests: RRF fusion ordering and BM25 sparse index, without any
vector store or embedding model."""

from langchain_core.documents import Document

from app.retrieval.hybrid import reciprocal_rank_fusion
from app.retrieval.sparse import SparseIndex


def _doc(doc_id: str, text: str = "text") -> Document:
    return Document(page_content=text, metadata={"doc_id": doc_id, "citation": doc_id})


def test_reciprocal_rank_fusion_ranks_items_found_by_both_signals_higher():
    dense = [_doc("a"), _doc("b"), _doc("c")]
    from app.retrieval.sparse import SparseHit

    sparse = [
        SparseHit(doc_id="c", text="text", metadata={"doc_id": "c"}),
        SparseHit(doc_id="a", text="text", metadata={"doc_id": "a"}),
    ]

    fused = reciprocal_rank_fusion(dense, sparse)
    fused_ids = [d.metadata["doc_id"] for d in fused]

    # "a" (dense rank 1, sparse rank 2) and "c" (dense rank 3, sparse rank 1) are found
    # by both signals, so both should outrank "b", which only the dense pass found.
    assert fused_ids.index("a") < fused_ids.index("b")
    assert fused_ids.index("c") < fused_ids.index("b")


def test_reciprocal_rank_fusion_includes_sparse_only_hits():
    dense = [_doc("a")]
    from app.retrieval.sparse import SparseHit

    sparse = [SparseHit(doc_id="z", text="sparse only", metadata={"doc_id": "z"})]

    fused = reciprocal_rank_fusion(dense, sparse)
    assert {d.metadata["doc_id"] for d in fused} == {"a", "z"}


def test_sparse_index_search_and_round_trip(tmp_path):
    records = [
        {
            "doc_id": "gdpr-article-6#0",
            "text": "lawfulness of processing consent contract legal obligation",
            "metadata": {},
        },
        {
            "doc_id": "gdpr-article-17#0",
            "text": "right to erasure right to be forgotten delete personal data",
            "metadata": {},
        },
        {
            "doc_id": "gdpr-article-33#0",
            "text": "notification of a personal data breach supervisory authority",
            "metadata": {},
        },
        {
            "doc_id": "gdpr-article-83#0",
            "text": "general conditions for imposing administrative fines turnover",
            "metadata": {},
        },
    ]
    index = SparseIndex(records)

    hits = index.search("erasure forgotten", k=5)
    assert hits and hits[0].doc_id == "gdpr-article-17#0"

    path = tmp_path / "index.jsonl"
    index.save(path)
    reloaded = SparseIndex.load(path)
    reloaded_hits = reloaded.search("erasure forgotten", k=5)
    assert reloaded_hits[0].doc_id == "gdpr-article-17#0"


def test_sparse_index_search_on_empty_index_returns_empty():
    assert SparseIndex([]).search("anything", k=5) == []


def test_rerank_orders_by_cross_encoder_score_and_truncates(monkeypatch):
    from app.retrieval import hybrid

    class _FakeReranker:
        def predict(self, pairs):
            # Score inversely to input order, so reranking visibly changes the order.
            return list(range(len(pairs), 0, -1))

    monkeypatch.setattr(hybrid, "get_reranker", lambda: _FakeReranker())

    docs = [_doc("a"), _doc("b"), _doc("c")]
    reranked = hybrid.rerank("query", docs, top_n=2)

    assert [d.metadata["doc_id"] for d in reranked] == ["a", "b"]  # highest fake scores first
    assert len(reranked) == 2


def test_rerank_empty_documents_returns_empty():
    from app.retrieval import hybrid

    assert hybrid.rerank("query", [], top_n=3) == []
