"""Dense semantic retrieval over transcript + caption text (paraphrase queries
that BM25 misses: "reads him his rights" -> Miranda wording)."""

from __future__ import annotations

from pathlib import Path

from ..registry import register
from ..schema import Doc, Hit
from ..store import VectorIndex


@register("retriever", "dense_text")
class DenseTextRetriever:
    def __init__(self, embedder, index_path: str | Path,
                 modalities: list[str] | None = None):
        self.embedder = embedder
        self.modalities = modalities or ["transcript", "caption", "event"]
        self.vindex = VectorIndex(Path(index_path))

    def index(self, docs: list[Doc]) -> None:
        docs = [d for d in docs if d.modality in self.modalities]
        new = [d for d in docs if d.doc_id not in set(self.vindex.ids)]
        if not new:
            return
        vectors = self.embedder.embed_docs([d.text for d in new])
        self.vindex.add([d.doc_id for d in new], vectors)

    def search(self, query: str, k: int) -> list[Hit]:
        results = self.vindex.search(self.embedder.embed_query(query), k)
        return [
            Hit(doc_id=doc_id, score=score, rank=rank, retriever="dense_text")
            for rank, (doc_id, score) in enumerate(results, start=1)
        ]
