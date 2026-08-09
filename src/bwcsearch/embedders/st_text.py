"""Text embeddings via sentence-transformers. Model choice is config; the
default is small and fast — at this corpus size the embedder is not the
bottleneck on quality, the verifier is."""

from __future__ import annotations

import numpy as np

from ..registry import register


@register("text_embedder", "sentence_transformers")
class STTextEmbedder:
    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer

        self.model_name = model
        self.model = SentenceTransformer(model)
        # bge models want an instruction prefix on queries, not on documents
        self.query_prefix = (
            "Represent this sentence for searching relevant passages: "
            if "bge" in model
            else ""
        )

    def embed_docs(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=64, show_progress_bar=False)

    def embed_query(self, query: str) -> np.ndarray:
        return self.model.encode([self.query_prefix + query])[0]
