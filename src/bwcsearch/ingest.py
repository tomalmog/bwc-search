"""Ingest pipeline: video file -> cached artifacts -> Docs + vector indexes.

Stages are independent and cached by (input, config) content hash, so swapping
one component re-runs only its own stage. Each stage writes Docs in the
canonical schema; indexes are (re)built from the Doc store at search time.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from rich.console import Console

from .cache import stage_key
from .media import extract_audio, extract_frames, frame_timestamp, probe
from .schema import Doc, Modality
from .store import VectorIndex
from .system import System

console = Console()


def ingest_video(system: System, video_path: Path, stages: list[str]) -> None:
    meta = probe(video_path)
    vid = meta.video_id
    console.print(f"[bold]{vid}[/]: {meta.duration_s/60:.1f} min, {meta.width}x{meta.height}")

    if "transcript" in stages:
        _run_stage(system, vid, "transcript", video_path, system.cfg["transcriber"],
                   lambda d: _transcribe(system, video_path, vid, d))
    if "frames" in stages:
        _run_stage(system, vid, "frames", video_path, system.cfg["frames"],
                   lambda d: _embed_frames(system, video_path, vid, d))
    if "captions" in stages:
        _run_stage(system, vid, "captions", video_path, system.cfg["captioner"],
                   lambda d: _caption(system, video_path, vid, d))
    if "audio_events" in stages:
        _run_stage(system, vid, "audio_events", video_path, system.cfg["audio_tagger"],
                   lambda d: _tag_audio(system, video_path, vid, d))


def _run_stage(system: System, vid: str, stage: str, video_path: Path, cfg: dict, fn) -> None:
    key = stage_key([video_path], cfg)
    done = system.cache.get(stage, vid, key, "docs.jsonl")
    if done:
        docs = [Doc.model_validate_json(line) for line in done.read_text().splitlines()]
        system.docs.add(docs)
        console.print(f"  {stage}: cached ({len(docs)} docs)")
        return
    t0 = time.time()
    out_dir = system.cache.put_dir(stage, vid, key)
    docs = fn(out_dir)
    (out_dir / "docs.jsonl").write_text("".join(d.model_dump_json() + "\n" for d in docs))
    system.docs.add(docs)
    console.print(f"  {stage}: {len(docs)} docs in {time.time()-t0:.0f}s")


def _transcribe(system: System, video_path: Path, vid: str, out_dir: Path) -> list[Doc]:
    wav = out_dir / "audio.wav"
    if not wav.exists():
        extract_audio(video_path, wav)
    return system.transcriber.transcribe(wav, vid)


def _embed_frames(system: System, video_path: Path, vid: str, out_dir: Path) -> list[Doc]:
    fcfg = system.cfg["frames"]
    fps = fcfg.get("fps", 0.5)
    frames_dir = out_dir / "jpg"
    frames = sorted(frames_dir.glob("frame_*.jpg")) if frames_dir.exists() else []
    if not frames:
        frames = extract_frames(video_path, frames_dir, fps=fps, height=fcfg.get("height", 448))
    vectors = system.frame_embedder.embed_images(frames)
    docs = []
    for f in frames:
        ts = frame_timestamp(f, fps)
        docs.append(Doc(
            doc_id=f"{vid}/frame/{f.stem.split('_')[1]}",
            video_id=vid, t_start=ts, t_end=ts + 1.0 / fps,
            modality=Modality.FRAME, text="",
            source=f"siglip/{system.cfg['frame_embedder'].get('model', '')}",
            extra={"path": str(f)},
        ))
    index = VectorIndex(system.data_dir / "frame_vectors.npz")
    new = [i for i, d in enumerate(docs) if d.doc_id not in set(index.ids)]
    if new:
        index.add([docs[i].doc_id for i in new], vectors[new])
    return docs


def _caption(system: System, video_path: Path, vid: str, out_dir: Path) -> list[Doc]:
    from .media import make_chunk

    ccfg = system.cfg["captioner"]
    chunk_s = ccfg.get("chunk_seconds", 300)
    meta = probe(video_path)
    transcript_docs = [d for d in system.docs.by_modality("transcript") if d.video_id == vid]
    docs: list[Doc] = []
    n_chunks = int(meta.duration_s // chunk_s) + 1
    for i in range(n_chunks):
        start = i * chunk_s
        dur = min(chunk_s, meta.duration_s - start)
        if dur < 2:
            continue
        chunk_file = out_dir / f"chunk_{i:03d}.mp4"
        if not chunk_file.exists():
            make_chunk(video_path, chunk_file, start, dur)
        transcript_text = _transcript_slice(transcript_docs, start, start + dur)
        chunk_docs = system.captioner.caption(chunk_file, vid, start, transcript_text)
        docs.extend(chunk_docs)
        console.print(f"    chunk {i+1}/{n_chunks}: {len(chunk_docs)} docs")
        (out_dir / "progress.json").write_text(json.dumps({"done": i + 1, "of": n_chunks}))
    return docs


def _tag_audio(system: System, video_path: Path, vid: str, out_dir: Path) -> list[Doc]:
    wav = next(out_dir.parent.glob("transcript-*/audio.wav"), None)
    if wav is None:
        wav = extract_audio(video_path, out_dir / "audio.wav")
    return system.audio_tagger.tag(wav, vid)


def _transcript_slice(docs: list[Doc], t0: float, t1: float) -> str:
    """Transcript lines inside [t0, t1], rendered with clip-local timestamps to
    match the clip the captioner sees."""
    lines = []
    for d in sorted(docs, key=lambda d: d.t_start):
        if d.t_end <= t0 or d.t_start >= t1:
            continue
        local = max(0.0, d.t_start - t0)
        m, s = divmod(int(local), 60)
        lines.append(f"[{m}:{s:02d}] {d.text}")
    return "\n".join(lines)
