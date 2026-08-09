"""Zero-shot audio event tagging with CLAP (audio-text contrastive model).

Answers the class of query the transcript provably cannot: "raised voice",
sirens, gunshots — prosody and non-speech sound. Windows are scored against a
fixed prompt set; windows above threshold become searchable audio_event Docs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..registry import register
from ..schema import Doc, Modality

EVENT_PROMPTS = {
    "shouting": "a person shouting or yelling angrily",
    "siren": "an emergency vehicle siren wailing",
    "gunshot": "a gunshot firing",
    "crying": "a person crying or sobbing",
    "dog": "a dog barking aggressively",
    "glass": "glass breaking or shattering",
}
# Null classes absorb ordinary audio so softmax can't force an event out of
# nothing — a window only becomes a Doc when a target class beats these too.
NULL_PROMPTS = {
    "_speech": "people talking in a calm normal voice",
    "_quiet": "quiet background noise and silence",
    "_traffic": "road noise, wind, and traffic",
    "_radio": "distorted police radio chatter",
}
WINDOW_S = 5.0


@register("audio_tagger", "clap")
class ClapTagger:
    def __init__(self, model: str = "laion/clap-htsat-unfused", threshold: float = 0.55):
        import torch
        from transformers import ClapModel, ClapProcessor

        self.torch = torch
        self.model = ClapModel.from_pretrained(model).eval()
        self.processor = ClapProcessor.from_pretrained(model)
        self.threshold = threshold
        with torch.no_grad():
            all_prompts = {**EVENT_PROMPTS, **NULL_PROMPTS}
            inputs = self.processor(text=list(all_prompts.values()), return_tensors="pt",
                                    padding=True)
            self.text_emb = _norm(_tensor(self.model.get_text_features(**inputs)).numpy())

    def tag(self, audio: Path, video_id: str) -> list[Doc]:
        import soundfile as sf

        wav, sr = sf.read(audio)
        assert sr == 48000 or sr == 16000, f"unexpected sample rate {sr}"
        # CLAP expects 48 kHz; cheap linear resample is fine for tagging
        if sr != 48000:
            idx = np.linspace(0, len(wav) - 1, int(len(wav) * 48000 / sr))
            wav = np.interp(idx, np.arange(len(wav)), wav)
            sr = 48000
        win = int(WINDOW_S * sr)
        docs = []
        names = list(EVENT_PROMPTS) + list(NULL_PROMPTS)
        for i in range(0, len(wav) - win // 2, win):
            clip = wav[i : i + win]
            inputs = self.processor(audio=clip, sampling_rate=sr, return_tensors="pt")
            with self.torch.no_grad():
                a = _norm(_tensor(self.model.get_audio_features(**inputs)).numpy())
            sims = (a @ self.text_emb.T)[0]
            probs = _softmax(sims * 20)
            best = int(np.argmax(probs))
            t0 = i / sr
            if names[best].startswith("_") or probs[best] < self.threshold:
                continue
            docs.append(Doc(
                doc_id=f"{video_id}/audio/{int(t0)}",
                video_id=video_id, t_start=t0, t_end=t0 + WINDOW_S,
                modality=Modality.AUDIO_EVENT,
                text=f"audio event: {names[best]} ({EVENT_PROMPTS[names[best]]})",
                source="clap", extra={"label": names[best], "prob": float(probs[best])},
            ))
        return docs


def _tensor(out):
    """transformers 5.x returns a ModelOutput from get_*_features; 4.x a tensor."""
    return out.pooler_output if hasattr(out, "pooler_output") else out


def _norm(v: np.ndarray) -> np.ndarray:
    return v / np.clip(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12, None)


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()
