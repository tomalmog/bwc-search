"""Contract tests: every registered retriever implementation must satisfy the
same Retriever behavior. This is what makes a swap safe — tests target the
Protocol, not any single implementation."""

import pytest

import bwcsearch.system  # noqa: F401  (imports register all implementations)
from bwcsearch.registry import REGISTRY, build
from bwcsearch.schema import Doc, Hit, Modality


class FakeTextEmbedder:
    """Deterministic 'embedding': one dim per vocab word. No models in tests."""

    VOCAB = ["miranda", "rights", "vehicle", "night", "shirt"]

    def _vec(self, text):
        import numpy as np

        t = text.lower()
        return np.array([float(w in t) for w in self.VOCAB]) + 1e-6

    def embed_docs(self, texts):
        import numpy as np

        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, query):
        return self._vec(query)


DOCS = [
    Doc(doc_id=f"v1/t/{i}", video_id="v1", t_start=i * 10.0, t_end=i * 10 + 5,
        modality=Modality.TRANSCRIPT, text=text, source="test")
    for i, text in enumerate([
        "I'm reading you your Miranda rights now",
        "step out of the vehicle please",
        "unrelated chatter about lunch",
    ])
]


def make_retriever(name, tmp_path):
    if name == "bm25":
        return build("retriever", {"impl": "bm25"})
    if name == "dense_text":
        return build("retriever", {"impl": "dense_text", "index_path": tmp_path / "v.npz"},
                     embedder=FakeTextEmbedder())
    if name == "hybrid":
        return build("retriever", {"impl": "hybrid"}, retrievers=[
            make_retriever("bm25", tmp_path), make_retriever("dense_text", tmp_path)])
    pytest.skip(f"{name} needs model weights; covered by integration runs")


TESTABLE = [n for n in REGISTRY["retriever"] if n != "frames"]


@pytest.mark.parametrize("name", TESTABLE)
class TestRetrieverContract:
    def test_returns_ranked_hits(self, name, tmp_path):
        r = make_retriever(name, tmp_path)
        r.index(DOCS)
        hits = r.search("miranda rights", k=3)
        assert hits, f"{name} returned nothing for an on-corpus query"
        assert all(isinstance(h, Hit) for h in hits)
        assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
        assert hits[0].doc_id == "v1/t/0"

    def test_respects_k(self, name, tmp_path):
        r = make_retriever(name, tmp_path)
        r.index(DOCS)
        assert len(r.search("vehicle", k=1)) <= 1

    def test_empty_index_returns_empty(self, name, tmp_path):
        r = make_retriever(name, tmp_path)
        r.index([])
        assert r.search("anything", k=5) == []
