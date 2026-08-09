"""Hosted Whisper via OpenRouter's /audio/transcriptions endpoint.

The zero-local-compute hotswap for the transcriber seam (~$0.04/hr for
whisper-large-v3-turbo). The endpoint has a 25 MB multipart cap and a 60 s
upstream timeout, so audio is sent in ~10-minute chunks and segment timestamps
are re-offset to the video clock here, in the adapter — Docs always carry
absolute float seconds.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from ..config import openrouter_api_key
from ..openrouter import BASE_URL
from ..registry import register
from ..schema import Doc, Modality

CHUNK_S = 600


@register("transcriber", "openrouter")
class OpenRouterTranscriber:
    def __init__(self, model: str = "openai/whisper-large-v3-turbo"):
        self.model = model

    def transcribe(self, audio: Path, video_id: str) -> list[Doc]:
        import httpx

        duration = _duration(audio)
        docs: list[Doc] = []
        n = 0
        for offset in range(0, int(duration) + 1, CHUNK_S):
            chunk = _slice_audio(audio, offset, CHUNK_S)
            try:
                resp = httpx.post(
                    f"{BASE_URL}/audio/transcriptions",
                    headers={"Authorization": f"Bearer {openrouter_api_key()}"},
                    data={"model": self.model, "response_format": "verbose_json"},
                    files={"file": ("chunk.mp3", chunk.read_bytes(), "audio/mpeg")},
                    timeout=120,
                ).json()
            finally:
                chunk.unlink(missing_ok=True)
            for seg in resp.get("segments", []):
                text = seg["text"].strip()
                if not text:
                    continue
                docs.append(
                    Doc(
                        doc_id=f"{video_id}/transcript/{n}",
                        video_id=video_id,
                        t_start=offset + float(seg["start"]),
                        t_end=offset + float(seg["end"]),
                        modality=Modality.TRANSCRIPT,
                        text=text,
                        source=f"openrouter/{self.model}",
                    )
                )
                n += 1
        return docs


def _duration(audio: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(audio)],
        capture_output=True, text=True, check=True,
    ).stdout
    return float(out.strip())


def _slice_audio(audio: Path, start: int, dur: int) -> Path:
    out = Path(tempfile.mkstemp(suffix=".mp3")[1])
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", str(start), "-t", str(dur),
         "-i", str(audio), "-ac", "1", "-b:a", "48k", str(out)],
        check=True, capture_output=True,
    )
    return out
