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
audio transcript of that span:
---
{transcript}
---

Does this segment ACTUALLY match the query? Be strict: reject look-alikes (e.g. hands held
behind a back is not handcuffing unless cuffs are visible; radio audio is not a person
shouting on scene). Reply with JSON only:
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
        transcript = "\n".join(
            f"[{d.timespan()}] {d.text}" for d in seg.evidence if d.modality == "transcript"
        ) or "(no speech in this span)"
        checks = ""
        if self.checks:
            checks = "Conditions that must ALL hold:\n" + "\n".join(f"- {c}" for c in self.checks) + "\n"
        prompt = VERIFY_PROMPT.format(
            query=query, checks=checks, span=seg.timespan(), video=seg.video_id,
            transcript=transcript,
        )
        content = [{"type": "text", "text": prompt}] + [image_part(f) for f in frames]
        raw = chat(self.model, [{"role": "user", "content": content}], max_tokens=300)
        data = extract_json(raw)
        return {"match": bool(data.get("match")),
                "confidence": float(data.get("confidence", 0.0)),
                "reason": str(data.get("reason", ""))}

    def _segment_frames(self, seg: Segment) -> list:
        """Prefer frames already extracted at ingest; they carry exact timestamps."""
        from pathlib import Path

        frame_docs = [d for d in seg.evidence if d.modality == "frame" and "path" in d.extra]
        paths = [Path(d.extra["path"]) for d in frame_docs if Path(d.extra["path"]).exists()]
        if not paths:
            # Fall back to any ingested frames of this video within the span
            candidates = sorted(
                (Path(self.data_dir) / "cache").glob(f"{seg.video_id}/frames-*/jpg/frame_*.jpg")
            )
            fps_guess = 0.5
            paths = [
                p for p in candidates
                if seg.t_start <= (int(p.stem.split("_")[1]) - 1) / fps_guess <= seg.t_end
            ]
        if len(paths) > self.max_frames:
            step = len(paths) / self.max_frames
            paths = [paths[int(i * step)] for i in range(self.max_frames)]
        return paths
