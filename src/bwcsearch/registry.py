"""Component registry: the plug board.

Each swappable seam (transcriber, captioner, retriever, ...) has a named slot in
the registry. Config selects an implementation by name and passes the remaining
keys as constructor kwargs — swapping a component is a one-line YAML change:

    transcriber: {impl: mlx_whisper, model: large-v3-turbo}
    transcriber: {impl: openrouter, model: openai/whisper-large-v3-turbo}
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

REGISTRY: dict[str, dict[str, type]] = defaultdict(dict)


def register(kind: str, name: str):
    def deco(cls: type) -> type:
        REGISTRY[kind][name] = cls
        return cls

    return deco


def build(kind: str, cfg: dict[str, Any], **extra: Any) -> Any:
    cfg = dict(cfg)
    name = cfg.pop("impl")
    try:
        cls = REGISTRY[kind][name]
    except KeyError:
        known = ", ".join(sorted(REGISTRY[kind])) or "(none registered)"
        raise KeyError(f"No {kind} implementation named '{name}'. Known: {known}") from None
    return cls(**cfg, **extra)
