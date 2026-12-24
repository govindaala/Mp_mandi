"""Validation helpers for model-generated image sequences and final videos."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path


def validate_frame_sequence(frame_dir: str | Path, expected_count: int | None = None,
                            pattern: str = "%05d.png") -> list[Path]:
    """Require a zero-based, gap-free numbered PNG sequence before FFmpeg render."""
    directory = Path(frame_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Frame directory does not exist: {directory}")
    match = re.fullmatch(r"%0(\d+)d\.png", pattern)
    if not match:
        raise ValueError("Only numbered PNG patterns such as %05d.png are supported.")
    width = int(match.group(1))
    frames = sorted(directory.glob("*.png"))
    if not frames:
        raise FileNotFoundError(f"No PNG frames found in: {directory}")

    expected_names = [f"{index:0{width}d}.png" for index in range(len(frames))]
    actual_names = [path.name for path in frames]
    if actual_names != expected_names:
        missing = sorted(set(expected_names) - set(actual_names))
        unexpected = sorted(set(actual_names) - set(expected_names))
        raise ValueError(
            f"PNG sequence must start at frame 0 and contain no gaps; "
            f"missing={missing[:8]}, unexpected={unexpected[:8]}"
        )
    if expected_count is not None and len(frames) != expected_count:
        raise ValueError(
            f"Generated frame count mismatch: expected {expected_count}, found {len(frames)}."
        )
    return frames


def probe_video(path: str | Path) -> dict:
    """Read final video metadata, including decoded frame count and audio presence."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Video does not exist: {source}")
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-show_streams",
         "-show_format", "-of", "json", str(source)],
        text=True, capture_output=True
    )
    if result.returncode:
        raise RuntimeError(f"ffprobe failed for {source}: {result.stderr[-2000:]}")
    import json
    data = json.loads(result.stdout)
    videos = [stream for stream in data.get("streams", []) if stream.get("codec_type") == "video"]
    if not videos:
        raise ValueError(f"No video stream found in: {source}")
    video = videos[0]
    rate = video.get("avg_frame_rate") or video.get("r_frame_rate") or "0/1"
    numerator, denominator = rate.split("/", 1)
    fps = float(numerator) / float(denominator) if float(denominator) else 0.0
    return {
        "width": int(video.get("width") or 0),
        "height": int(video.get("height") or 0),
        "fps": fps,
        "frame_count": int(video.get("nb_read_frames") or video.get("nb_frames") or 0),
        "duration_seconds": float(data.get("format", {}).get("duration") or 0),
        "has_audio": any(stream.get("codec_type") == "audio" for stream in data.get("streams", [])),
    }
