"""Content-hash stage caching (DVC-style, in ~40 lines).

Each ingest stage's output directory is keyed by a hash of (input file identity,
the stage's config subtree). Re-running with the same inputs is a no-op; swapping
an implementation or changing its config re-runs only that stage.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def file_fingerprint(path: Path) -> str:
    """Identity of an input file without hashing gigabytes: path + size + mtime."""
    st = path.stat()
    return f"{path.resolve()}:{st.st_size}:{int(st.st_mtime)}"


def stage_key(inputs: list[Path], stage_cfg: dict[str, Any]) -> str:
    payload = json.dumps(
        {"inputs": [file_fingerprint(p) for p in inputs], "cfg": stage_cfg},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


class StageCache:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def dir_for(self, stage: str, video_id: str, key: str) -> Path:
        return self.root / video_id / f"{stage}-{key}"

    def get(self, stage: str, video_id: str, key: str, filename: str) -> Path | None:
        p = self.dir_for(stage, video_id, key) / filename
        return p if p.exists() else None

    def put_dir(self, stage: str, video_id: str, key: str) -> Path:
        d = self.dir_for(stage, video_id, key)
        d.mkdir(parents=True, exist_ok=True)
        return d
