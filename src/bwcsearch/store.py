"""Doc store and vector index.

JSONL for docs, numpy for vectors. At this corpus size (~7k vectors per video
hour) brute-force cosine is instant; a server vector DB would be cargo cult.
Both live behind small classes so a LanceDB/FAISS swap stays local to this file.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .schema import Doc


class DocStore:
    def __init__(self, path: Path):
        self.path = path
        self._docs: dict[str, Doc] = {}
        if path.exists():
            with open(path) as f:
                for line in f:
                    doc = Doc.model_validate_json(line)
                    self._docs[doc.doc_id] = doc

    def add(self, docs: list[Doc]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            for doc in docs:
                if doc.doc_id in self._docs:
                    continue
                self._docs[doc.doc_id] = doc
                f.write(doc.model_dump_json() + "\n")

    def get(self, doc_id: str) -> Doc:
        return self._docs[doc_id]

    def all(self) -> list[Doc]:
        return list(self._docs.values())

    def by_modality(self, *modalities: str) -> list[Doc]:
        wanted = set(modalities)
        return [d for d in self._docs.values() if d.modality in wanted]

    def __len__(self) -> int:
        return len(self._docs)


class VectorIndex:
    """Brute-force cosine over L2-normalized vectors, persisted as .npz."""

    def __init__(self, path: Path):
        self.path = path
        self.ids: list[str] = []
        self.matrix: np.ndarray | None = None
        if path.exists():
            data = np.load(path, allow_pickle=False)
            self.ids = [str(i) for i in data["ids"]]
            self.matrix = data["vectors"]

    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        vectors = _normalize(vectors)
        self.matrix = vectors if self.matrix is None else np.vstack([self.matrix, vectors])
        self.ids.extend(ids)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.path, ids=np.array(self.ids), vectors=self.matrix)

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[str, float]]:
        if self.matrix is None or not self.ids:
            return []
        q = _normalize(query_vec.reshape(1, -1))[0]
        sims = self.matrix @ q
        top = np.argsort(-sims)[:k]
        return [(self.ids[i], float(sims[i])) for i in top]

    def __len__(self) -> int:
        return len(self.ids)


def _normalize(v: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.clip(norms, 1e-12, None)


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def save_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2))
