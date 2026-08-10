"""VLM verification reranker: the precision stage.

Retrieval proposes; this disposes. For each candidate segment the VLM sees the
actual frames plus the transcript span and answers: does this segment really
match the query? Explicit yes/no with confidence — negation, attribute binding,
and counting are checked here because embedding similarity provably cannot.

Abstention falls out for free: segments below the confidence threshold are
dropped by the caller, and an empty result is a valid, precise answer.
"""

from __future__ import annotations

import concurrent.futures as cf

from ..media import extract_frames
from ..openrouter import chat, extract_json, image_part
from ..registry import register
from ..schema import Segment

VERIFY_PROMPT = """\
You are verifying a search result over police body-worn camera footage.

Search query: "{query}"
{checks}
Below are frames sampled from a candidate segment ({span} of video {video}), plus the
audio transcript of that span and its immediate surroundings:
---
{transcript}
---
{captions}

Does this segment ACTUALLY match the query? Judge the query on its own terms:
- A visual query needs visual evidence; a spoken/audio query is satisfied by the transcript
  alone — do not demand visual proof of something said.
- Be strict about look-alikes: hands held behind a back is not handcuffing unless cuffs are
  visible; radio audio is not a person shouting on scene; slang in the transcript is not the
  literal thing (e.g. "snow"/"ice" as drug slang is not weather).
- If the frames are too dark, blurry, or ambiguous to POSITIVELY confirm a visual query,
  answer false — night glare and compression noise are not evidence. Specks, streaks, or
  haze lit by headlights or flashlights at night are camera noise, dust, or insects — not
  snow, rain, or smoke unless unmistakable across multiple frames.
Reply with JSON only:
{{"match": true/false, "confidence": 0.0-1.0, "reason": "one sentence citing what you see/hear"}}
"""


@register("reranker", "vlm_verify")
class VLMVerifyReranker:
    def __init__(self, model: str = "google/gemini-3-flash-preview",
                 max_frames: int = 6, max_segments: int = 10,
                 confidence_threshold: float = 0.5, workers: int = 4,
                 data_dir: str = "data"):
        self.model = model
        self.max_frames = max_frames
        self.max_segments = max_segments
        self.workers = workers
        self.confidence_threshold = confidence_threshold  # read by search.py
        self.data_dir = data_dir
        self.checks: list[str] = []  # set per-query by search.py from the plan

    def rerank(self, query: str, segments: list[Segment]) -> list[Segment]:
        segments = segments[: self.max_segments]
        with cf.ThreadPoolExecutor(self.workers) as pool:
            futures = {pool.submit(self._verify, query, s): s for s in segments}
            for fut in cf.as_completed(futures):
                seg = futures[fut]
                try:
                    verdict = fut.result()
                except Exception as e:  # verification failure -> keep, flag, mid confidence
                    seg.verdict, seg.confidence = f"verifier error: {e}", 0.5
                    continue
                seg.confidence = verdict["confidence"] if verdict["match"] else 0.0
                seg.verdict = verdict["reason"]
        segments.sort(key=lambda s: (-(s.confidence or 0), -s.score))
        return segments

    def _verify(self, query: str, seg: Segment) -> dict:
        frames = self._segment_frames(seg)
        transcript = self._transcript_context(seg) or "(no speech in this span)"
        checks = ""
        if self.checks:
            checks = "Conditions that must ALL hold:\n" + "\n".join(f"- {c}" for c in self.checks) + "\n"
        caption_docs = self._captions_overlapping(seg)
        captions = ""
        if caption_docs:
            # Sampled frames can miss short-lived detail (a legible plate, a brief
            # action) that the ingest-time captioner, which saw full-rate video, did
            # catch. Hints only — the captioner can also hallucinate.
            captions = (
                "Machine-generated descriptions of this span from full-video analysis "
                "(hints only — they may contain errors; if frames CONTRADICT a description, "
                "trust the frames. But frames here are sparse samples: a brief action can fall "
                "between them, so a description explicitly reporting the queried event, "
                "uncontradicted by frames or transcript, supports a match at moderate "
                "confidence):\n"
                + "\n".join(f"- [{d.timespan()}] {d.text[:300]}" for d in caption_docs[:6])
                + "\n"
            )
        prompt = VERIFY_PROMPT.format(
            query=query, checks=checks, span=seg.timespan(), video=seg.video_id,
            transcript=transcript, captions=captions,
        )
        content = [{"type": "text", "text": prompt}] + [image_part(f) for f in frames]
        raw = chat(self.model, [{"role": "user", "content": content}], max_tokens=300)
        data = extract_json(raw)
        return {"match": bool(data.get("match")),
                "confidence": float(data.get("confidence", 0.0)),
                "reason": str(data.get("reason", ""))}

    def _captions_overlapping(self, seg: Segment, pad_s: float = 10.0):
        """All caption/audio-event docs overlapping the span, from the store —
        the retrieval cluster's evidence subset can miss the one caption that
        describes the event (e.g. a 10s foot pursuit inside a 20s segment)."""
        from pathlib import Path

        from ..store import DocStore

        if not hasattr(self, "_docs"):
            self._docs = DocStore(Path(self.data_dir) / "docs.jsonl")
        t0, t1 = seg.t_start - pad_s, seg.t_end + pad_s
        docs = [d for d in self._docs.by_modality("caption", "audio_event")
                if d.video_id == seg.video_id and d.t_end > t0 and d.t_start < t1]
        return sorted(docs, key=lambda d: d.t_start)

    def _transcript_context(self, seg: Segment, pad_s: float = 20.0) -> str:
        """Transcript of the segment plus `pad_s` of surroundings, from the doc
        store — a 2-second retrieval sliver is not enough context to judge."""
        from ..store import DocStore
        from pathlib import Path

        if not hasattr(self, "_docs"):
            self._docs = DocStore(Path(self.data_dir) / "docs.jsonl")
        t0, t1 = seg.t_start - pad_s, seg.t_end + pad_s
        lines = [
            f"[{d.timespan()}] {d.text}"
            for d in sorted(self._docs.by_modality("transcript"), key=lambda d: d.t_start)
            if d.video_id == seg.video_id and d.t_end > t0 and d.t_start < t1
        ]
        return "\n".join(lines[:60])

    def _segment_frames(self, seg: Segment) -> list:
        """Prefer frames already extracted at ingest; they carry exact timestamps."""
        from pathlib import Path

        # Sample from a padded window: a short action (foot pursuit, a thrown punch)
        # can sit right at the segment edge and between sparse samples.
        pad = 10.0
        candidates = sorted(
            (Path(self.data_dir) / "cache").glob(f"{seg.video_id}/frames-*/jpg/frame_*.jpg")
        )
        fps_guess = 0.5
        paths = [
            p for p in candidates
            if seg.t_start - pad <= (int(p.stem.split("_")[1]) - 1) / fps_guess <= seg.t_end + pad
        ]
        if len(paths) > self.max_frames:
            step = len(paths) / self.max_frames
            paths = [paths[int(i * step)] for i in range(self.max_frames)]
        return paths
