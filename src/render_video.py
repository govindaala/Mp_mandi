"""Final CPU-side render. Intended to run on GitHub Actions, not Kaggle."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def run(cmd: list[str]) -> None:
    p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}\n{p.stderr[-5000:]}")


def render(frame_dir: str, source_video: str, output_video: str,
           fps: float | None = None, pattern: str = "%05d.png") -> str:
    frames = Path(frame_dir)
    source = Path(source_video)
    output = Path(output_video)
    if not source.is_file():
        raise FileNotFoundError(f"Original source video missing: {source}")
    if not frames.is_dir() or not list(frames.glob("*.png")):
        raise FileNotFoundError(f"No rendered PNG frames found in: {frames}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if fps is None:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=r_frame_rate", "-of", "json", str(source)],
            text=True, capture_output=True, check=True
        )
        rate = json.loads(probe.stdout)["streams"][0]["r_frame_rate"]
        a, b = rate.split("/")
        fps = float(a) / float(b)

    # Encode image sequence and remux original audio. -shortest avoids trailing audio.
    silent = output.with_name(output.stem + "_silent.mp4")
    run(["ffmpeg", "-y", "-framerate", str(fps), "-i", str(frames / pattern),
         "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
         "-pix_fmt", "yuv420p", str(silent)])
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
