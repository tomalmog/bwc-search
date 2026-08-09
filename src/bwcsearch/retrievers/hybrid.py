"""Hybrid retrieval: compose any set of Retrievers, merge by Reciprocal Rank
Fusion. RRF is rank-based, so BM25's unbounded scores and cosine's ~[0,1] fuse
without normalization — raw scores across retrievers are never comparable.

This class taking Retriever *instances* is the proof the seam composes: the
hybrid is itself a Retriever and can be nested or swapped like any other.
"""

from __future__ import annotations

from collections import defaultdict

from ..registry import register
from ..schema import Doc, Hit


@register("retriever", "hybrid")
class HybridRetriever:
    def __init__(self, retrievers: list, weights: list[float] | None = None, rrf_k: int = 60):
        self.retrievers = retrievers
        self.weights = weights or [1.0] * len(retrievers)
        self.rrf_k = rrf_k

    def index(self, docs: list[Doc]) -> None:
        for r in self.retrievers:
            r.index(docs)

    def search(self, query: str, k: int) -> list[Hit]:
        return self.fuse({f"r{i}": r.search(query, k * 2) for i, r in enumerate(self.retrievers)}, k)

    def fuse(self, hits_by_stream: dict[str, list[Hit]], k: int) -> list[Hit]:
        """RRF over named result streams; also used by the query planner to fuse
        per-sub-query streams with per-modality weights."""
        weights = {f"r{i}": w for i, w in enumerate(self.weights)}
        scores: dict[str, float] = defaultdict(float)
        sources: dict[str, list[str]] = defaultdict(list)
        for stream, hits in hits_by_stream.items():
            w = weights.get(stream, 1.0)
            for hit in hits:
                scores[hit.doc_id] += w / (self.rrf_k + hit.rank)
                sources[hit.doc_id].append(hit.retriever)
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:k]
        return [
            Hit(doc_id=doc_id, score=score, rank=rank,
                retriever="+".join(dict.fromkeys(sources[doc_id])))
            for rank, (doc_id, score) in enumerate(ranked, start=1)
        ]
