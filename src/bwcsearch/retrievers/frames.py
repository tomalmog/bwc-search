"""Visual retrieval: text query -> SigLIP space -> nearest frames. Frame Docs
are created at ingest (one per sampled frame, text = "" placeholder); this
retriever matches queries against the frame vector index."""

from __future__ import annotations

from pathlib import Path

from ..registry import register
from ..schema import Hit
from ..store import VectorIndex


@register("retriever", "frames")
class FrameRetriever:
    def __init__(self, embedder, index_path: str | Path):
        self.embedder = embedder
        self.vindex = VectorIndex(Path(index_path))

    def index(self, docs) -> None:
        # Frame vectors are written at ingest time (ingest.py) because they come
        # from images, not Doc text. Nothing to do at query-index time.
        return

    def search(self, query: str, k: int) -> list[Hit]:
        qvec = self.embedder.embed_text([query])[0]
        results = self.vindex.search(qvec, k)
        return [
            Hit(doc_id=doc_id, score=score, rank=rank, retriever="frames")
            for rank, (doc_id, score) in enumerate(results, start=1)
        ]
