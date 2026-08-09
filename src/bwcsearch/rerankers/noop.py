"""Identity reranker: retrieval order passes through untouched. Exists so
'no verification' is a config value, not a code path — the ablation configs
swap this in to measure what the verifier buys."""

from __future__ import annotations

from ..registry import register
from ..schema import Segment


@register("reranker", "noop")
class NoopReranker:
    def __init__(self, **_: object):
        pass

    def rerank(self, query: str, segments: list[Segment]) -> list[Segment]:
        for s in segments:
            s.confidence = 1.0
        return segments
