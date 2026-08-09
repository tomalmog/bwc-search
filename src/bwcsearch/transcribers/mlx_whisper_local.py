"""Local Whisper via MLX (Apple Silicon). Free, ~50x realtime for turbo.

Hallucination guards matter on bodycam audio: Whisper invents text over silence,
wind, and sirens, and hallucinated text that matches a query is a precision
disaster. We filter segments the same way WhisperX does: no-speech probability,
average log-probability, and compression ratio (repetition loops).
"""

from __future__ import annotations

from pathlib import Path

from ..registry import register
from ..schema import Doc, Modality


@register("transcriber", "mlx_whisper")
class MlxWhisperTranscriber:
    def __init__(
        self,
        model: str = "mlx-community/whisper-large-v3-turbo",
        no_speech_threshold: float = 0.6,
        logprob_threshold: float = -1.0,
        compression_ratio_threshold: float = 2.4,
    ):
        self.model = model
        self.no_speech_threshold = no_speech_threshold
        self.logprob_threshold = logprob_threshold
        self.compression_ratio_threshold = compression_ratio_threshold

    def transcribe(self, audio: Path, video_id: str) -> list[Doc]:
        import mlx_whisper

        result = mlx_whisper.transcribe(
            str(audio),
            path_or_hf_repo=self.model,
            word_timestamps=True,
            condition_on_previous_text=False,  # reduces hallucination carry-over
        )
        docs = []
        for i, seg in enumerate(result["segments"]):
            if self._is_hallucination(seg):
                continue
            text = seg["text"].strip()
            if not text:
                continue
            docs.append(
                Doc(
                    doc_id=f"{video_id}/transcript/{i}",
                    video_id=video_id,
                    t_start=float(seg["start"]),
                    t_end=float(seg["end"]),
                    modality=Modality.TRANSCRIPT,
                    text=text,
                    source=f"mlx_whisper/{self.model.split('/')[-1]}",
                    extra={
                        "avg_logprob": seg.get("avg_logprob"),
                        "no_speech_prob": seg.get("no_speech_prob"),
                    },
                )
            )
        return docs

    def _is_hallucination(self, seg: dict) -> bool:
        return (
            seg.get("no_speech_prob", 0.0) > self.no_speech_threshold
            and seg.get("avg_logprob", 0.0) < self.logprob_threshold
        ) or seg.get("compression_ratio", 0.0) > self.compression_ratio_threshold
