"""Hybrid retrieval: vector search + BM25, fused with Reciprocal Rank Fusion, then
reranked by a cross-encoder. BM25 catches exact terms that embeddings miss."""

from functools import lru_cache

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from app.config import get_settings
from app.retrieval.sparse import SparseHit, get_sparse_index
from app.retrieval.vectorstore import get_vectorstore

RRF_K = 60  # standard constant from the original RRF paper


@lru_cache
def get_reranker() -> CrossEncoder:
    return CrossEncoder(get_settings().reranker_model)


def _doc_key(doc: Document) -> str:
    return doc.metadata.get("doc_id", doc.page_content[:64])


def reciprocal_rank_fusion(dense_docs: list[Document], sparse_hits: list[SparseHit]) -> list[Document]:
    scores: dict[str, float] = {}
    docs_by_key: dict[str, Document] = {}

    for rank, doc in enumerate(dense_docs):
        key = _doc_key(doc)
        docs_by_key[key] = doc
        scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_K + rank + 1)

    for rank, hit in enumerate(sparse_hits):
        docs_by_key.setdefault(hit.doc_id, Document(page_content=hit.text, metadata=hit.metadata))
        scores[hit.doc_id] = scores.get(hit.doc_id, 0.0) + 1.0 / (RRF_K + rank + 1)

    ranked_keys = sorted(scores, key=lambda k: scores[k], reverse=True)
    return [docs_by_key[key] for key in ranked_keys]


def rerank(query: str, documents: list[Document], top_n: int) -> list[Document]:
    if not documents:
        return []
    reranker = get_reranker()
    pairs = [(query, doc.page_content) for doc in documents]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(documents, scores, strict=True), key=lambda pair: pair[1], reverse=True)
    return [doc for doc, _ in ranked[:top_n]]


def hybrid_retrieve(query: str) -> list[Document]:
    settings = get_settings()
    dense_docs = get_vectorstore().similarity_search(query, k=settings.retrieval_top_k)
    sparse_hits = get_sparse_index().search(query, k=settings.retrieval_top_k)
    fused = reciprocal_rank_fusion(dense_docs, sparse_hits)
    return rerank(query, fused, top_n=settings.rerank_top_n)
