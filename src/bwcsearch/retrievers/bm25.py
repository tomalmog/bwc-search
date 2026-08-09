"""Lexical retrieval over transcript + caption text. Exact-phrase queries
("Miranda rights", plate strings) are where BM25 beats dense embeddings."""

from __future__ import annotations

import bm25s

from ..registry import register
from ..schema import Doc, Hit


@register("retriever", "bm25")
class BM25Retriever:
    def __init__(self, modalities: list[str] | None = None):
        self.modalities = modalities or ["transcript", "caption", "event"]
        self._ids: list[str] = []
        self._bm25: bm25s.BM25 | None = None

    def index(self, docs: list[Doc]) -> None:
        docs = [d for d in docs if d.modality in self.modalities]
        self._ids = [d.doc_id for d in docs]
        if not docs:
            return
        corpus_tokens = bm25s.tokenize([d.text for d in docs], show_progress=False)
        self._bm25 = bm25s.BM25()
        self._bm25.index(corpus_tokens, show_progress=False)

    def search(self, query: str, k: int) -> list[Hit]:
        if self._bm25 is None or not self._ids:
            return []
        k = min(k, len(self._ids))
        tokens = bm25s.tokenize([query], show_progress=False)
        ids, scores = self._bm25.retrieve(tokens, k=k, show_progress=False)
        hits = []
        for rank, (i, score) in enumerate(zip(ids[0], scores[0], strict=True), start=1):
            if score <= 0:
                continue
            hits.append(Hit(doc_id=self._ids[i], score=float(score), rank=rank, retriever="bm25"))
        return hits
