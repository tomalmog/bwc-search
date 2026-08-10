"""VLM chunk captioner via OpenRouter. One call per chunk produces BOTH prose
event descriptions and structured attributes (the BriefCam-style filterable
layer), with the ASR transcript in-prompt as a temporal anchor.

Timestamps: the VLM reports chunk-local MM:SS (reliable at 5-min scale); we add
the chunk offset ourselves. Model-emitted absolute timestamps over long video
are documented to drift, so they are never requested.

The model is a config string, so gemini <-> qwen3-vl is a one-line swap.
"""

from __future__ import annotations

from pathlib import Path

from ..openrouter import chat, extract_json, video_part
from ..registry import register
from ..schema import Doc, Modality

CAPTION_PROMPT = """\
You are indexing police body-worn camera footage for a searchable evidence system.
This clip starts at {offset} into the source video. Timestamps below are CLIP-LOCAL (from 0:00).

The (possibly imperfect) audio transcript of this clip, with clip-local times:
---
{transcript}
---

Watch the clip and report every distinct event or notable observation. Reply with JSON only:
{{
  "events": [
    {{
      "start": "M:SS", "end": "M:SS",
      "description": "1-2 sentences: who/what/where, concrete and factual",
      "action": "short verb phrase, e.g. 'traffic stop', 'handcuffing', 'foot pursuit', 'conversation', or null",
      "people": ["visible people with attributes, e.g. 'man in red t-shirt'"],
      "vehicles": ["visible vehicles with color/type, e.g. 'white sedan'"],
      "objects": ["notable objects, e.g. 'handgun', 'flashlight'"],
      "plates": ["license plate text if clearly legible, else omit"],
      "lighting": "day|night|indoor|dusk",
      "audio": "notable non-speech audio: shouting, siren, radio chatter, gunshot, or null"
    }}
  ]
}}

Rules:
- Only describe what is actually visible or audible. Do not infer or embellish.
- Cover the whole clip; a quiet stretch is one event with description "uneventful driving" etc.
- Report plates ONLY if you can read the characters confidently.
"""


@register("captioner", "vlm")
class VLMCaptioner:
    def __init__(self, model: str = "google/gemini-3-flash-preview", chunk_seconds: int = 300):
        self.model = model
        self.chunk_seconds = chunk_seconds  # read by ingest to size chunks

    def caption(self, chunk: Path, video_id: str, t_offset: float,
                transcript_text: str) -> list[Doc]:
        prompt = CAPTION_PROMPT.format(
            offset=_fmt(t_offset), transcript=transcript_text or "(no speech)"
        )
        raw = chat(
            self.model,
            [{"role": "user", "content": [{"type": "text", "text": prompt}, video_part(chunk)]}],
            max_tokens=8192,
        )
        events = extract_json(raw).get("events", [])
        docs = []
        for j, ev in enumerate(events):
            t0 = t_offset + _parse(ev.get("start", "0:00"))
            t1 = t_offset + _parse(ev.get("end") or ev.get("start", "0:00"))
            desc = (ev.get("description") or "").strip()
            if not desc:
                continue
            attrs = {k: ev.get(k) for k in ("action", "people", "vehicles", "objects",
                                            "plates", "lighting", "audio") if ev.get(k)}
            # Lighting goes into the text as a tag so "at night"/"daylight" queries
            # can retrieve on it — metadata-only fields are invisible to BM25/dense.
            searchable = " | ".join(
                [desc]
                + ([f"[{attrs['lighting']} scene]"] if attrs.get("lighting") else [])
                + [str(v) for k, v in attrs.items() if k != "lighting"]
            )
            docs.append(Doc(
                doc_id=f"{video_id}/caption/{int(t_offset)}-{j}",
                video_id=video_id, t_start=t0, t_end=max(t1, t0 + 1),
                modality=Modality.CAPTION, text=searchable,
                source=f"vlm/{self.model}", extra=attrs,
            ))
        return docs


def _parse(ts: str) -> float:
    parts = [float(p) for p in str(ts).replace(",", ".").split(":")]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0]


def _fmt(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"
