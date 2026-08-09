"""The ports: one Protocol per swappable seam.

Implementations register themselves under a seam name (see registry.py) and are
structurally typed — they never import these Protocols. Contract tests in
tests/test_contracts.py run every registered implementation against the same
assertions, which is what keeps a swap from being a rewrite.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from .schema import Doc, Hit

if TYPE_CHECKING:
    import numpy as np

    from .schema import Segment


@runtime_checkable
class Transcriber(Protocol):
    def transcribe(self, audio: Path, video_id: str) -> list[Doc]: ...


@runtime_checkable
class Captioner(Protocol):
    def caption(self, chunk: Path, video_id: str, t_offset: float,
                transcript_text: str) -> list[Doc]: ...


@runtime_checkable
class FrameEmbedder(Protocol):
    def embed_images(self, paths: list[Path]) -> "np.ndarray": ...
    def embed_text(self, queries: list[str]) -> "np.ndarray": ...


@runtime_checkable
class TextEmbedder(Protocol):
    def embed_docs(self, texts: list[str]) -> "np.ndarray": ...
    def embed_query(self, query: str) -> "np.ndarray": ...


@runtime_checkable
class AudioTagger(Protocol):
    def tag(self, audio: Path, video_id: str) -> list[Doc]: ...


@runtime_checkable
class Retriever(Protocol):
    def index(self, docs: list[Doc]) -> None: ...
    def search(self, query: str, k: int) -> list[Hit]: ...


@runtime_checkable
class Reranker(Protocol):
    def rerank(self, query: str, segments: list["Segment"]) -> list["Segment"]: ...
