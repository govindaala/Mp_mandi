"""Input validation and durable packaging for video-replacement jobs.

This module does not launch a model. It creates a reproducible job directory
that a separately validated inference adapter can consume.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Iterable

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def probe_video(path: str | Path) -> dict:
    source = Path(path)
    if not source.is_file() or source.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError("Source must be an existing MP4, MOV, MKV or WebM video.")
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(source)],
        text=True, capture_output=True
    )
    if result.returncode:
        raise ValueError(f"ffprobe could not read the source video: {result.stderr[-1000:]}")
    data = json.loads(result.stdout)
    video_streams = [s for s in data.get("streams", []) if s.get("codec_type") == "video"]
    if not video_streams:
        raise ValueError("Source file contains no video stream.")
    stream = video_streams[0]
    duration = float(data.get("format", {}).get("duration") or stream.get("duration") or 0)
    if duration <= 0:
        raise ValueError("Source video duration could not be determined.")
    return {
        "duration_seconds": duration,
        "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0),
        "fps": stream.get("avg_frame_rate") or stream.get("r_frame_rate"),
        "has_audio": any(s.get("codec_type") == "audio" for s in data.get("streams", [])),
    }


def validate_reference_images(paths: Iterable[str | Path], max_images: int = 6) -> list[Path]:
    images = [Path(p) for p in paths]
    if not images:
        raise ValueError("At least one reference image is required.")
    if len(images) > max_images:
        raise ValueError(f"At most {max_images} reference images can be uploaded.")
    for image in images:
        if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported or missing reference image: {image.name}")
        try:
            from PIL import Image
            with Image.open(image) as im:
                im.verify()
        except Exception as exc:
            raise ValueError(f"Reference image is unreadable: {image.name}") from exc
    return images


def create_job(source_video: str | Path, reference_images: Iterable[str | Path],
               jobs_root: str | Path = "jobs") -> dict:
    """Copy validated inputs and write a manifest; does not start inference."""
    source = Path(source_video)
    video_info = probe_video(source)
    refs = validate_reference_images(reference_images)
    job_id = uuid.uuid4().hex
    job_dir = Path(jobs_root) / job_id
    input_dir = job_dir / "input"
    input_dir.mkdir(parents=True, exist_ok=False)

    copied_video = input_dir / ("source" + source.suffix.lower())
    shutil.copy2(source, copied_video)
    copied_refs = []
    for index, ref in enumerate(refs, start=1):
        target = input_dir / f"reference_{index:02d}{ref.suffix.lower()}"
        shutil.copy2(ref, target)
        copied_refs.append(str(target))

    manifest = {
        "job_id": job_id,
        "status": "inputs_validated_waiting_for_model_adapter",
        "source_video": str(copied_video),
        "reference_images": copied_refs,
        "video": video_info,
        "reference_image_count": len(copied_refs),
        "inference_started": False,
        "notes": [
            "Inputs are validated and packaged.",
            "No model weights were downloaded and no GPU inference was started.",
            "The selected MimicMotion candidate consumes one reference image; multi-view fusion is not supported by its upstream inference entrypoint."
        ]
    }
    manifest_path = job_dir / "job_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest
