"""Canonical data contracts shared by every pipeline stage.

Every ingester (transcriber, captioner, audio tagger, plate reader) emits `Doc`s;
every retriever consumes `Doc`s and returns `Hit`s. Timestamps are always float
seconds from the start of the source video — adapters normalize whatever their
backend returns (ms, SRT strings, chunk-local offsets) before a Doc is created.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field


class Modality(StrEnum):
    TRANSCRIPT = "transcript"
    CAPTION = "caption"
    FRAME = "frame"
    AUDIO_EVENT = "audio_event"
    EVENT = "event"  # structured event row (typed, filterable)


class Doc(BaseModel):
    """One timestamped, searchable piece of evidence extracted from a video."""

    doc_id: str
    video_id: str
    t_start: float
    t_end: float
    modality: Modality
    text: str
    source: str  # which component produced this, e.g. "mlx_whisper/large-v3-turbo"
    extra: dict = Field(default_factory=dict)  # speaker, lighting, plate text, scores, ...

    def timespan(self) -> str:
        return f"{_fmt_ts(self.t_start)}-{_fmt_ts(self.t_end)}"


class Hit(BaseModel):
    """A retrieval result. `score` scales differ across retrievers (BM25 is
    unbounded, cosine is ~[0,1]) — fusion must use `rank`, never raw scores."""

    doc_id: str
    score: float
    rank: int
    retriever: str


class Segment(BaseModel):
    """A merged, presentable answer span: adjacent hits from one video collapsed
    into a single time range with its supporting evidence."""

    video_id: str
    t_start: float
    t_end: float
    score: float
    evidence: list[Doc]
    verdict: str | None = None  # verifier's yes/no + reasoning, when verification ran
    confidence: float | None = None

    def timespan(self) -> str:
        return f"{_fmt_ts(self.t_start)}-{_fmt_ts(self.t_end)}"


class VideoMeta(BaseModel):
    video_id: str
    path: Path
    duration_s: float
    width: int
    height: int


def _fmt_ts(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
