"""Builds the wired system from a config dict. This is the only module that
knows how components plug together; everything else sees Protocols."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

# Importing implementation packages registers them.
from . import audiotags, captioners, embedders, rerankers, retrievers, transcribers  # noqa: F401
from .cache import StageCache
from .registry import build
from .store import DocStore


class System:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.data_dir = Path(cfg.get("data_dir", "data"))
        self.cache = StageCache(self.data_dir / "cache")
        self.docs = DocStore(self.data_dir / "docs.jsonl")

    @cached_property
    def transcriber(self):
        return build("transcriber", self.cfg["transcriber"])

    @cached_property
    def text_embedder(self):
        return build("text_embedder", self.cfg["text_embedder"])

    @cached_property
    def frame_embedder(self):
        return build("frame_embedder", self.cfg["frame_embedder"])

    @cached_property
    def captioner(self):
        return build("captioner", self.cfg["captioner"])

    @cached_property
    def audio_tagger(self):
        return build("audio_tagger", self.cfg["audio_tagger"])

    @cached_property
    def retriever(self):
        return self._build_retriever(self.cfg["retriever"])

    @cached_property
    def reranker(self):
        return build("reranker", self.cfg["reranker"], data_dir=str(self.data_dir))

    def _build_retriever(self, cfg: dict):
        cfg = dict(cfg)
        if cfg.get("impl") == "hybrid":
            members = [self._build_retriever(m) for m in cfg.pop("members")]
            return build("retriever", cfg, retrievers=members)
        if cfg.get("impl") == "dense_text":
            # Separate vector files per modality subset so ablation configs
            # (e.g. transcript-only) never search vectors another config indexed.
            mods = "-".join(cfg.get("modalities", ["transcript", "caption", "event"]))
            cfg.setdefault("index_path", self.data_dir / f"text_vectors_{mods}.npz")
            return build("retriever", cfg, embedder=self.text_embedder)
        if cfg.get("impl") == "frames":
            cfg.setdefault("index_path", self.data_dir / "frame_vectors.npz")
            return build("retriever", cfg, embedder=self.frame_embedder)
        return build("retriever", cfg)
