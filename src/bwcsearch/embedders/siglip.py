"""SigLIP 2 frame embeddings (text queries land in the same space).

Frame-level retrieval is a deliberate choice over video-native encoders:
bodycam footage is a continuous slow take, and open joint video-text models
underperform (see README research notes). This is the recall layer only —
attribute binding and negation are resolved by the verifier, never by cosine.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..registry import register


@register("frame_embedder", "siglip")
class SiglipEmbedder:
    def __init__(self, model: str = "google/siglip2-base-patch16-256", batch_size: int = 32):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = AutoModel.from_pretrained(model).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model)
        self.batch_size = batch_size

    def embed_images(self, paths: list[Path]) -> np.ndarray:
        import torch
        from PIL import Image

        chunks = []
        for i in range(0, len(paths), self.batch_size):
            batch = [Image.open(p).convert("RGB") for p in paths[i : i + self.batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            with torch.no_grad():
                feats = _tensor(self.model.get_image_features(**inputs))
            chunks.append(feats.cpu().float().numpy())
        return np.vstack(chunks)

    def embed_text(self, queries: list[str]) -> np.ndarray:
        import torch

        inputs = self.processor(
            text=queries, return_tensors="pt", padding="max_length", max_length=64, truncation=True
        ).to(self.device)
        with torch.no_grad():
            feats = _tensor(self.model.get_text_features(**inputs))
        return feats.cpu().float().numpy()


def _tensor(out):
    """transformers 5.x returns a ModelOutput from get_*_features; 4.x a tensor."""
    if hasattr(out, "pooler_output"):
        return out.pooler_output
    return out
