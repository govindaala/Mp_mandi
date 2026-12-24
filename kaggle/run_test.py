"""One-off Kaggle T4 runner for the exact MP Mandi person-replacement test.

Inputs are supplied by the Kaggle notebook upload widget. The script uses the
first/front panel of the five-view contact sheet because the pinned upstream
One-to-All 1.3B_2 inference contract accepts one reference image only.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("RUN:", " ".join(map(str, cmd)), flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, text=True)
    if proc.returncode:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(map(str, cmd))}")


def install_runtime() -> None:
    # Keep Kaggle's preinstalled CUDA-enabled torch; do not replace it.
    run([sys.executable, "-m", "pip", "install", "-q",
         "diffusers==0.33.0", "transformers==4.40.1", "accelerate==0.29.3",
         "numpy==1.26.4", "opencv-python-headless==4.8.0.74",
         "imageio==2.37.0", "imageio-ffmpeg==0.6.0", "decord",
         "einops", "timm", "ftfy", "pandarallel", "onnxruntime",
         "huggingface_hub", "safetensors", "Pillow"])


def download_models(work: Path, upstream: Path) -> tuple[Path, Path]:
    from huggingface_hub import snapshot_download

    pretrained = upstream / "pretrained_models"
    checkpoints = upstream / "checkpoints"
    pretrained.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)

    print("MODEL_DOWNLOAD_STAGE=pose_preprocessing", flush=True)
    snapshot_download(
        repo_id="FrancisRing/StableAnimator",
        allow_patterns=["DWPose/*"],
        local_dir=str(pretrained),
        repo_type="model",
    )
    snapshot_download(
        repo_id="Wan-AI/Wan2.2-Animate-14B",
        allow_patterns=["process_checkpoint/det/*", "process_checkpoint/pose2d/*"],
        local_dir=str(pretrained),
        repo_type="model",
    )

    print("MODEL_DOWNLOAD_STAGE=wan21_base_1.3b", flush=True)
    snapshot_download(
        repo_id="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        local_dir=str(pretrained / "Wan2.1-T2V-1.3B-Diffusers"),
        repo_type="model",
    )

    print("MODEL_DOWNLOAD_STAGE=one_to_all_1.3b_2", flush=True)
    checkpoint_dir = checkpoints / "One-to-All-1.3b_2"
    snapshot_download(
        repo_id="MochunniaN1/One-to-All-1.3b_2",
        local_dir=str(checkpoint_dir),
        repo_type="model",
    )

    print("MODEL_DOWNLOAD_STAGE=sam2.1_small", flush=True)
    import urllib.request
    sam2_checkpoint = work / "sam2.1_hiera_small.pt"
    if not sam2_checkpoint.is_file():
        urllib.request.urlretrieve(
            "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt",
            sam2_checkpoint,
        )
    return checkpoint_dir, sam2_checkpoint


def track_person_and_object(video_path: Path, work: Path, sam2_repo: Path,
                            sam2_checkpoint: Path) -> tuple[Path, Path]:
    import cv2
    import numpy as np
    import torch

    from sam2.build_sam import build_sam2_video_predictor
    from src.sam2_tracking import extract_frames

    frames_dir = work / "source_frames"
    count = extract_frames(video_path, frames_dir)
    first = cv2.imread(str(frames_dir / "00000.jpg"))
    if first is None:
        raise RuntimeError("Could not read first source frame.")
    height, width = first.shape[:2]

    # Coordinates are deliberately fixed for the supplied 720x1280 test clip.
    # If a different video is uploaded later, this test-specific prompt must change.
    if (width, height) != (720, 1280):
        raise RuntimeError(
            f"This first-test prompt is calibrated for 720x1280; got {width}x{height}. "
            "Do not silently apply the wrong person/object prompt to another clip."
        )
    person_point = np.array([[400, 820]], dtype=np.float32)
    object_box = np.array([356, 696, 376, 718], dtype=np.float32)

    cfg = sam2_repo / "sam2" / "configs" / "sam2.1" / "sam2.1_hiera_s.yaml"
    if not cfg.is_file():
        cfg = sam2_repo / "configs" / "sam2.1" / "sam2.1_hiera_s.yaml"
    if not cfg.is_file() or not sam2_checkpoint.is_file():
        raise FileNotFoundError("SAM2.1 config or checkpoint is missing.")

    predictor = build_sam2_video_predictor(
        str(cfg), str(sam2_checkpoint), device="cuda"
    )
    state = predictor.init_state(video_path=str(frames_dir))
    predictor.add_new_points_or_box(
        inference_state=state, frame_idx=0, obj_id=1,
        points=person_point, labels=np.array([1], dtype=np.int32),
    )
    # Separate small held item layer. If SAM2 cannot segment this prompt reliably,
    # the runner stops rather than claiming the held object was preserved.
    predictor.add_new_points_or_box(
        inference_state=state, frame_idx=0, obj_id=2, box=object_box,
    )

    person_dir, object_dir = work / "person_masks", work / "held_object_masks"
    person_dir.mkdir(parents=True, exist_ok=True)
    object_dir.mkdir(parents=True, exist_ok=True)
    seen_person, seen_object = set(), set()
    with torch.inference_mode():
        for frame_idx, object_ids, logits in predictor.propagate_in_video(state):
            ids = list(object_ids)
            for obj_id, output_dir, seen in (
                (1, person_dir, seen_person), (2, object_dir, seen_object)
            ):
                if obj_id not in ids:
                    continue
                mask = (logits[ids.index(obj_id)] > 0).detach().cpu().numpy().squeeze().astype(np.uint8) * 255
                if mask.shape != (height, width):
                    mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
                cv2.imwrite(str(output_dir / f"{int(frame_idx):05d}.png"), mask)
                seen.add(int(frame_idx))

    predictor.reset_state(state)
    del predictor, state
    gc.collect()
    torch.cuda.empty_cache()

    if not seen_person or not seen_object:
        raise RuntimeError(
            f"SAM2 masks incomplete: person={len(seen_person)}, held_object={len(seen_object)}"
        )
    # Missing masks are not filled by copying distant masks: fail on gaps.
    expected = set(range(count))
    for label, seen in (("person", seen_person), ("held object", seen_object)):
        missing = sorted(expected - seen)
        if missing:
            raise RuntimeError(f"SAM2 {label} masks missing {len(missing)} frames; first={missing[:10]}")
    return person_dir, object_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--reference-sheet", required=True)
    parser.add_argument("--output", default="/kaggle/working/mp_mandi_result.mp4")
    parser.add_argument("--skip-install", action="store_true")
    args = parser.parse_args()

    video = Path(args.video).resolve()
    sheet = Path(args.reference_sheet).resolve()
    output = Path(args.output).resolve()
    if not video.is_file() or not sheet.is_file():
        raise FileNotFoundError("Both uploaded source video and reference contact sheet are required.")

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle GPU is not enabled. In Notebook settings choose GPU T4 x2 or T4.")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("CUDA:", torch.version.cuda, flush=True)

    # Hard safety gate: never download model weights or spend GPU time until
    # the selected backend is explicitly marked production-ready and enabled.
    from src.model_preflight import read_model_config, inspect_runtime, evaluate_preflight
    preflight = evaluate_preflight(read_model_config(), inspect_runtime())
    print("MODEL_PREFLIGHT=" + json.dumps(preflight, indent=2), flush=True)
    if not preflight["ok"]:
        raise RuntimeError("Model preflight blocked before any model download/inference.")

    work = Path("/kaggle/working/mp_mandi_job")
    work.mkdir(parents=True, exist_ok=True)
    if not args.skip_install:
        install_runtime()

    from src.reference_views import split_contact_sheet, select_single_reference
    views = split_contact_sheet(sheet, work / "reference_views", views=5)
    reference = select_single_reference(views, preferred_view=1)
    print("REFERENCE_SOURCE=uploaded_contact_sheet_front_panel", flush=True)
    print("REFERENCE_VIEWS_SPLIT=5; MODEL_REFERENCE_COUNT=1 (upstream limitation)", flush=True)

    upstream = work / "One-to-All-Animation"
    if not upstream.exists():
        run(["git", "clone", "--filter=blob:none", "https://github.com/ssj9596/One-to-All-Animation.git", str(upstream)])
    run(["git", "checkout", "b3c9d886c93c43e767b995e93968708ee2d410cb"], cwd=upstream)
    checkpoint_dir, sam2_checkpoint = download_models(work, upstream)
    sam2_repo = work / "segment-anything-2"
    if not sam2_repo.exists():
        run(["git", "clone", "--depth", "1", "https://github.com/facebookresearch/sam2.git", str(sam2_repo)])
    run([sys.executable, "-m", "pip", "install", "-q", "-e", str(sam2_repo)])

    # SAM2 is loaded first and unloaded before One-to-All to fit a 16 GB T4.
    person_masks, object_masks = track_person_and_object(
        video, work, sam2_repo, sam2_checkpoint
    )

    from src.one_to_all_adapter import prepare_pose_cache, generate_frames
    cache_dir = prepare_pose_cache(
        upstream / "video-generation", video, [reference], work / "input_cache"
    )
    generated_dir = work / "generated_frames"
    generation = generate_frames(
        upstream / "video-generation", checkpoint_dir, cache_dir, generated_dir,
        prompt="A woman in a blue denim jacket and blue jeans, white sneakers, natural human running motion.",
    )
    if generation["frame_count"] <= 0:
        raise RuntimeError("One-to-All returned no generated frames.")

    # Return raw model frames and masks. Final compositing/rendering happens on GitHub CPU.
    payload = work / "mp_mandi_payload"
    payload.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copytree(generated_dir, payload / "generated_frames", dirs_exist_ok=True)
    shutil.copytree(person_masks, payload / "person_masks", dirs_exist_ok=True)
    shutil.copytree(object_masks, payload / "held_object_masks", dirs_exist_ok=True)
    report = {
        "status": "completed",
        "source_video": str(video),
        "reference_sheet": str(sheet),
        "reference_views_split": 5,
        "model_reference_views_used": 1,
        "model": "One-to-All Animation 1.3B_2",
        "sam2": "SAM2.1 Hiera Small",
        "frame_count": generation["frame_count"],
        "fps": generation["fps"],
        "resolution_generated": generation["resolution"],
        "output": "GitHub Actions final render stage",
        "audio_source": "original_video",
        "background_strategy": "SAM2 person mask composite",
        "held_object_strategy": "separate SAM2 mask restored from source",
        "caveats": [
            "First-test prompts are calibrated to this exact 720x1280 clip.",
            "One-to-All consumes only the front panel; current upstream does not fuse all five views.",
            "The object mask is prompted on the first frame and may need visual QA.",
            "FP16 One-to-All inference on Kaggle T4 is experimental and this run is the first runtime test."
        ]
    }
    report_path = payload / "result_manifest.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    archive = Path("/kaggle/working/mp_mandi_payload.zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for item in sorted(payload.rglob("*")):
            if item.is_file():
                bundle.write(item, item.relative_to(payload.parent))
    print(json.dumps(report, indent=2), flush=True)
    print("PAYLOAD_READY=" + str(archive) + f" bytes={archive.stat().st_size}", flush=True)


if __name__ == "__main__":
    main()
