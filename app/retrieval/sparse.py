"""BM25 keyword search over a JSONL snapshot of the chunks (written at ingestion)."""

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.config import SPARSE_INDEX_PATH

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class SparseHit:
    doc_id: str
    text: str
    metadata: dict


class SparseIndex:
    def __init__(self, records: list[dict]):
        self._records = records
        self._bm25 = BM25Okapi([_tokenize(r["text"]) for r in records]) if records else None

    @classmethod
    def load(cls, path: Path) -> "SparseIndex":
        if not path.exists():
            return cls([])
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return cls(records)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for record in self._records:
                f.write(json.dumps(record) + "\n")

    def search(self, query: str, k: int) -> list[SparseHit]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [
            SparseHit(
                doc_id=self._records[i]["doc_id"],
                text=self._records[i]["text"],
                metadata=self._records[i]["metadata"],
            )
            for i in ranked
            if scores[i] > 0
        ]


@lru_cache
def get_sparse_index() -> SparseIndex:
    return SparseIndex.load(SPARSE_INDEX_PATH)
