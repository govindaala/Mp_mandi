"""Experimental adapter for the pinned One-to-All 1.3B_2 upstream code.

This is deliberately gated: it requires a single reference image, the upstream
preprocessing checkpoints, the base Wan2.1 1.3B model, and the One-to-All
checkpoint to be present locally. It never downloads weights itself.

FP16 is selected for T4 compatibility, but the complete model path remains
runtime-unverified until a controlled Kaggle test passes.
"""
from __future__ import annotations

import glob
import importlib.util
import os
import sys
import subprocess
from pathlib import Path
from typing import Any

UPSTREAM_REPOSITORY = "ssj9596/One-to-All-Animation"
UPSTREAM_COMMIT = "b3c9d886c93c43e767b995e93968708ee2d410cb"
DEFAULT_IMAGE_GUIDANCE = 2.5
DEFAULT_POSE_GUIDANCE = 1.5
MAX_SHORT_SIDE = 384


def validate_inputs(reference_images: list[str | Path]) -> Path:
    """Fail closed rather than silently ignoring extra reference photos."""
    if len(reference_images) != 1:
        raise ValueError(
            "One-to-All 1.3B_2 currently accepts exactly one reference image. "
            "Multiple uploaded photos are not fused by the upstream inference code."
        )
    ref = Path(reference_images[0]).resolve()
    if not ref.is_file():
        raise FileNotFoundError(f"Reference image not found: {ref}")
    return ref


def _validate_upstream_checkout(root: Path) -> None:
    git_dir = root.parent / ".git"
    if not git_dir.exists():
        raise RuntimeError("Expected a Git checkout of One-to-All-Animation; refusing an unpinned source tree.")
    result = subprocess.run(
        ["git", "-C", str(root.parent), "rev-parse", "HEAD"],
        text=True, capture_output=True
    )
    if result.returncode or result.stdout.strip() != UPSTREAM_COMMIT:
        actual = result.stdout.strip() if result.returncode == 0 else result.stderr.strip()
        raise RuntimeError(
            f"One-to-All source revision mismatch: expected {UPSTREAM_COMMIT}, got {actual}"
        )


def _validate_model_files(root: Path, checkpoint_dir: str | Path) -> None:
    model_root = root.parent / "pretrained_models"
    required = [
        model_root / "Wan2.1-T2V-1.3B-Diffusers" / "config.json",
        root / "configs" / "wan2.1_t2v_1.3b.json",
        root / "configs" / "wan2.1_t2v_1.3b_controlnet_2.json",
        root / "configs" / "wan2.1_t2v_1.3b_refextractor_2d_withmask2.json",
    ]
    missing = [str(path) for path in required if not path.exists()]
    ckpt_files = list(Path(checkpoint_dir).glob("*.safetensors"))
    if missing or not ckpt_files:
        raise FileNotFoundError(
            f"One-to-All model files incomplete; missing={missing}, checkpoint_shards={len(ckpt_files)}"
        )


def _load_upstream(video_generation_dir: str | Path):
    root = Path(video_generation_dir).resolve()
    _validate_upstream_checkout(root)
    inference_file = root / "inference_1.3b.py"
    if not inference_file.is_file():
        raise FileNotFoundError(f"One-to-All inference file missing: {inference_file}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    os.chdir(root)
    spec = importlib.util.spec_from_file_location("one_to_all_inference_13b", inference_file)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the pinned One-to-All inference entrypoint.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("One-to-All inference requires a CUDA GPU.")
    capability = torch.cuda.get_device_capability(0)
    if capability < (7, 0):
        raise RuntimeError(f"GPU compute capability {capability} is below the FP16 target.")
    # build_pipe reads this module global for VAE, text encoder, transformer and pipeline.
    module.model_dtype = torch.float16
    return module, torch


def prepare_pose_cache(
    video_generation_dir: str | Path,
    source_video: str | Path,
    reference_images: list[str | Path],
    cache_root: str | Path,
) -> Path:
    """Run upstream DWPose/WanPose preprocessing for one reference and source video."""
    reference = validate_inputs(reference_images)
    root = Path(video_generation_dir).resolve()
    sys.path.insert(0, str(root)) if str(root) not in sys.path else None
    os.chdir(root)
    _validate_upstream_checkout(root)
    model_root = root.parent / "pretrained_models" / "process_checkpoint"
    preprocess_files = [
        model_root / "pose2d" / "vitpose_h_wholebody.onnx",
        model_root / "det" / "yolov10m.onnx",
    ]
    missing = [str(path) for path in preprocess_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required One-to-All pose preprocessing weights are missing: {missing}")
    import infer_preprocess

    infer_preprocess.cache_base_dir = str(Path(cache_root).resolve())
    infer_preprocess.process_one(
        reference_path=str(reference),
        video_path=str(Path(source_video).resolve()),
        frame_interval=1,
        do_align=True,
        alignmode="ref",
        h=None,
        w=None,
        face_change=True,
        head_change=False,
        without_face=False,
    )
    source_stem = Path(source_video).stem
    pattern = str(Path(cache_root).resolve() / f"ref_{reference.stem}_driven_{source_stem}_align_ref_*")
    matches = sorted(Path(p) for p in glob.glob(pattern) if Path(p).is_dir())
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one prepared pose cache, found {len(matches)} for {pattern}")
    required = ("image_input.png", "pose.mp4", "pose_input.png", "mask_input.png")
    missing = [name for name in required if not (matches[0] / name).is_file()]
    if missing:
        raise RuntimeError(f"Upstream preprocessing did not create required files: {missing}")
    return matches[0]


def generate_frames(
    video_generation_dir: str | Path,
    checkpoint_dir: str | Path,
    cache_dir: str | Path,
    output_frame_dir: str | Path,
    prompt: str = "",
    image_guidance: float = DEFAULT_IMAGE_GUIDANCE,
    pose_guidance: float = DEFAULT_POSE_GUIDANCE,
) -> dict[str, Any]:
    """Generate numbered PNG frames from one prepared upstream pose cache."""
    _validate_model_files(Path(video_generation_dir).resolve(), checkpoint_dir)
    module, torch = _load_upstream(video_generation_dir)
    cache = Path(cache_dir).resolve()
    output = Path(output_frame_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    for old in output.glob("*.png"):
        old.unlink()

    image_input = module.Image.open(cache / "image_input.png").convert("RGB")
    new_h, new_w = image_input.height, image_input.width
    if min(new_h, new_w) > MAX_SHORT_SIDE:
        if new_h < new_w:
            scale = MAX_SHORT_SIDE / new_h
            new_h, new_w = MAX_SHORT_SIDE, int(new_w * scale)
        else:
            scale = MAX_SHORT_SIDE / new_w
            new_w, new_h = MAX_SHORT_SIDE, int(new_h * scale)
    new_h, new_w = int(new_h // 16 * 16), int(new_w // 16 * 16)
    transform = module.partial(module.resizecrop, th=new_h, tw=new_w)
    image_input = transform(image_input)

    pose_tensor, fps = module.read_pose_video(str(cache / "pose.mp4"), transform)
    pose_input = transform(module.Image.open(cache / "pose_input.png").convert("RGB"))
    mask_input = transform(module.Image.open(cache / "mask_input.png").convert("L"))
    mask_np = module.np.array(mask_input, dtype=module.np.float32) / 255.0
    mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0).unsqueeze(2)
    src_pose = torch.from_numpy(module.np.array(pose_input)).unsqueeze(0).float()
    src_pose = src_pose.permute(0, 3, 1, 2) / 255.0 * 2 - 1
    src_pose = src_pose.unsqueeze(2)

    pipe = module.build_pipe("cuda:0", str(Path(checkpoint_dir).resolve()))
    total_frames = int(pose_tensor.shape[2])
    split_plan = module.build_split_plan(total_frames)
    generated: dict[int, Any] = {}
    try:
        for chunk_index, (start, end) in enumerate(split_plan):
            previous = None
            if start > 0:
                indices = range(start, start + module.OVERLAP_FRAMES)
                if all(index in generated for index in indices):
                    previous = [module.Image.fromarray(generated[index]) for index in indices]
            with torch.inference_mode():
                result = pipe(
                    image=image_input,
                    image_mask=mask_tensor,
                    control_video=pose_tensor[:, :, start:end],
                    prompt=prompt,
                    negative_prompt=module.negative_prompt,
                    height=new_h,
                    width=new_w,
                    num_frames=end - start,
                    image_guidance_scale=float(image_guidance),
                    pose_guidance_scale=float(pose_guidance),
                    num_inference_steps=30,
                    generator=torch.Generator(device="cuda:0").manual_seed(42 + chunk_index),
                    black_image_cfg=module.black_image_cfg,
                    black_pose_cfg=module.black_pose_cfg,
                    controlnet_conditioning_scale=module.controlnet_conditioning_scale,
                    return_tensor=True,
                    case1=module.case1,
                    token_replace=previous is not None,
                    prev_frames=previous,
                    image_pose=src_pose,
                ).frames
            frames = (result[0].detach().float().cpu() / 2 + 0.5).clamp(0, 1)
            frames = (frames.permute(1, 2, 3, 0).numpy() * 255).astype("uint8")
            for local_index, frame in enumerate(frames):
                global_index = start + local_index
                generated[global_index] = frame
                module.imageio.imwrite(str(output / f"{global_index:05d}.png"), frame)
            print(f"ONE_TO_ALL_CHUNK_COMPLETE index={chunk_index} range={start}:{end}")
    finally:
        del pipe
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    if len(generated) != total_frames or sorted(generated) != list(range(total_frames)):
        raise RuntimeError(
            f"Generated frame sequence incomplete: {len(generated)}/{total_frames}"
        )
    return {
        "frame_dir": str(output),
        "frame_count": total_frames,
        "fps": float(fps),
        "resolution": [new_w, new_h],
        "precision": "float16",
        "upstream_commit": UPSTREAM_COMMIT,
        "reference_image_count": 1,
        "runtime_status": "fp16_path_executed_but_quality_and_t4_stability_unverified",
    }
