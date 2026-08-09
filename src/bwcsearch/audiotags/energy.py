"""Loudness-spike tagger: a dependency-free 'raised voice' signal from RMS
energy relative to the file's own baseline. Complements CLAP (which hears
timbre) with plain amplitude — shouting is reliably louder than talking on the
same mic."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..registry import register
from ..schema import Doc, Modality

WINDOW_S = 3.0


@register("audio_tagger", "energy")
class EnergyTagger:
    def __init__(self, spike_db: float = 12.0):
        self.spike_db = spike_db  # dB above the file's median window loudness

    def tag(self, audio: Path, video_id: str) -> list[Doc]:
        import soundfile as sf

        wav, sr = sf.read(audio)
        win = int(WINDOW_S * sr)
        n = len(wav) // win
        if n == 0:
            return []
        rms = np.sqrt(np.mean(wav[: n * win].reshape(n, win) ** 2, axis=1) + 1e-12)
        db = 20 * np.log10(rms)
        docs = []
        for i, level in enumerate(db):
            # Rolling local baseline (±2 min): a shout must stand out from its own
            # surroundings — a global median fails when e.g. loud music runs throughout.
            lo, hi = max(0, i - 40), min(n, i + 40)
            neighborhood = db[lo:hi]
            baseline = np.median(neighborhood[neighborhood > -60] if
                                 (neighborhood > -60).any() else neighborhood)
            if level - baseline < self.spike_db:
                continue
            t0 = i * WINDOW_S
            docs.append(Doc(
                doc_id=f"{video_id}/energy/{int(t0)}",
                video_id=video_id, t_start=t0, t_end=t0 + WINDOW_S,
                modality=Modality.AUDIO_EVENT,
                text="audio event: loud speech or shouting (volume spike)",
                source="energy", extra={"db_over_baseline": float(level - baseline)},
            ))
        return docs
