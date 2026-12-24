"""Final CPU-side render. Intended to run on GitHub Actions, not Kaggle."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from src.output_validation import validate_frame_sequence


def run(cmd: list[str]) -> None:
    p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}\n{p.stderr[-5000:]}")


def source_frame_count(source: Path) -> int:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_frames", "-of", "json", str(source)],
        text=True, capture_output=True
    )
    if probe.returncode:
        raise RuntimeError(f"ffprobe could not count source frames: {probe.stderr[-2000:]}")
    streams = json.loads(probe.stdout).get("streams", [])
    count = int(streams[0].get("nb_read_frames") or 0) if streams else 0
    if count < 1:
        raise ValueError("Could not determine source video frame count.")
    return count


def render(frame_dir: str, source_video: str, output_video: str,
           fps: float | None = None, pattern: str = "%05d.png") -> str:
    frames = Path(frame_dir)
    source = Path(source_video)
    output = Path(output_video)
    if not source.is_file():
        raise FileNotFoundError(f"Original source video missing: {source}")
    expected_count = source_frame_count(source)
    validate_frame_sequence(frames, expected_count=expected_count, pattern=pattern)
    if fps is None:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=avg_frame_rate,r_frame_rate", "-of", "json", str(source)],
            text=True, capture_output=True, check=True
        )
        stream = json.loads(probe.stdout)["streams"][0]
        rate = stream.get("avg_frame_rate") or stream["r_frame_rate"]
        a, b = rate.split("/")
        fps = float(a) / float(b)
    if fps <= 0:
        raise ValueError("FPS must be greater than zero.")

    output.parent.mkdir(parents=True, exist_ok=True)
    silent = output.with_name(output.stem + "_silent.mp4")
    run(["ffmpeg", "-y", "-framerate", str(fps), "-i", str(frames / pattern),
         "-frames:v", str(expected_count), "-an", "-c:v", "libx264",
         "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(silent)])
    run(["ffmpeg", "-y", "-i", str(silent), "-i", str(source),
         "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac",
         "-shortest", "-movflags", "+faststart", str(output)])
    silent.unlink(missing_ok=True)
    return str(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", default="final_replacement.mp4")
    parser.add_argument("--fps", type=float)
    args = parser.parse_args()
    print(render(args.frames, args.source, args.output, args.fps))
