"""ffmpeg helpers: audio extraction, frame sampling, VLM-sized video chunks.

One implementation, deliberately not behind a Protocol — there is no plausible
second backend for "run ffmpeg".
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .schema import VideoMeta


def probe(path: Path) -> VideoMeta:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-show_entries", "format=duration",
            "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=True,
    ).stdout
    info = json.loads(out)
    return VideoMeta(
        video_id=path.stem,
        path=path,
        duration_s=float(info["format"]["duration"]),
        width=int(info["streams"][0]["width"]),
        height=int(info["streams"][0]["height"]),
    )


def extract_audio(video: Path, out_wav: Path, sample_rate: int = 16000) -> Path:
    """Mono 16 kHz WAV — what every ASR backend wants."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    _run([
        "ffmpeg", "-y", "-v", "error", "-i", str(video),
        "-vn", "-ac", "1", "-ar", str(sample_rate), str(out_wav),
    ])
    return out_wav


def extract_frames(video: Path, out_dir: Path, fps: float = 0.5, height: int = 448) -> list[Path]:
    """Sample frames at `fps`, named by their timestamp in centiseconds so the
    frame index carries its own clock: frame_0012350.jpg -> t=123.50s."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _run([
        "ffmpeg", "-y", "-v", "error", "-i", str(video),
        "-vf", f"fps={fps},scale=-2:{height}",
        "-frame_pts", "1", "-vsync", "vfr", "-q:v", "4",
        str(out_dir / "frame_%d.jpg"),
    ])
    # -frame_pts names files by output frame number; recover timestamps from fps
    frames = sorted(out_dir.glob("frame_*.jpg"), key=lambda p: int(p.stem.split("_")[1]))
    return frames


def frame_timestamp(frame_path: Path, fps: float) -> float:
    """Timestamp of a frame produced by extract_frames (1-based ffmpeg numbering)."""
    n = int(frame_path.stem.split("_")[1])
    return (n - 1) / fps


def make_chunk(video: Path, out_path: Path, start_s: float, dur_s: float,
               height: int = 480, fps: int = 1, video_kbps: int = 150) -> Path:
    """A small H.264 chunk sized for base64 upload to a VLM (OpenRouter caps
    payloads well below Gemini's own limits; ~13 MB raw is the safe ceiling).
    Token cost scales with duration, not bitrate, so compress hard."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _run([
        "ffmpeg", "-y", "-v", "error", "-ss", str(start_s), "-t", str(dur_s),
        "-i", str(video),
        "-vf", f"fps={fps},scale=-2:{height}", "-b:v", f"{video_kbps}k",
        "-c:v", "libx264", "-preset", "veryfast", "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "32k", "-ac", "1",
        str(out_path),
    ])
    return out_path


def _run(cmd: list[str]) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {' '.join(cmd)}\n{res.stderr[-2000:]}")
