"""Pinned Tencent MimicMotion 1.1 inference adapter (candidate; not production-approved).

This adapter generates a replacement-person video from one selected reference view
and source-video pose. It does NOT create person/object masks or composite the
original background. Those stages remain separate and are required downstream.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence

UPSTREAM_URL = "https://github.com/Tencent/MimicMotion.git"
UPSTREAM_COMMIT = "6907bdcc259a6a048d41a365e840d22274f9256c"
BASE_MODEL = "stabilityai/stable-video-diffusion-img2vid-xt-1-1"
CHECKPOINT_REPO = "tencent/MimicMotion"
POSE_REPO = "yzd-v/DWPose"


def run(command: Sequence[str], cwd: Path | None = None) -> None:
    print("RUN:", " ".join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), cwd=str(cwd) if cwd else None, check=True)


def patch_cpu_vae_decode(pipeline_file: str | Path) -> None:
    """Decode on the Kaggle T4 in small FP16 chunks, with a safe CPU fallback."""
    path = Path(pipeline_file)
    source = path.read_text(encoding="utf-8")
    old = "            self.vae.decoder.to(device)\\n            frames = self.decode_latents(latents, num_frames, decode_chunk_size)"
    new = """            # MP Mandi: keep VAE decode on the T4; small chunks limit peak VRAM.
            import time
            _vae_started = time.perf_counter()
            if torch.cuda.is_available() and str(device).startswith("cuda"):
                try:
                    self.vae.decoder.to(device)
                    _vae_dtype = next(self.vae.decoder.parameters()).dtype
                    _decode_chunk = min(int(decode_chunk_size or 2), 2)
                    torch.cuda.reset_peak_memory_stats(device)
                    torch.cuda.synchronize(device)
                    frames = self.decode_latents(
                        latents.to(device=device, dtype=_vae_dtype),
                        num_frames,
                        _decode_chunk,
                    )
                    torch.cuda.synchronize(device)
                    print(
                        "MIMIC_TIMING_VAE_DECODE_GPU_SECONDS="
                        + str(round(time.perf_counter() - _vae_started, 3)),
                        "VAE_GPU_PEAK_ALLOCATED_MB="
                        + str(round(torch.cuda.max_memory_allocated(device) / 1048576, 1)),
                        flush=True,
                    )
                except torch.cuda.OutOfMemoryError:
                    print("VAE_GPU_OOM_FALLBACK=CPU_FP32", flush=True)
                    self.vae.decoder.to("cpu", dtype=torch.float32)
                    torch.cuda.empty_cache()
                    frames = self.decode_latents(
                        latents.to(device="cpu", dtype=torch.float32),
                        num_frames,
                        1,
                    )
                    print(
                        "MIMIC_TIMING_VAE_DECODE_CPU_FALLBACK_SECONDS="
                        + str(round(time.perf_counter() - _vae_started, 3)),
                        flush=True,
                    )
            else:
                self.vae.decoder.to("cpu", dtype=torch.float32)
                frames = self.decode_latents(
                    latents.to(device="cpu", dtype=torch.float32), num_frames, 1
                )
                print(
                    "MIMIC_TIMING_VAE_DECODE_CPU_SECONDS="
                    + str(round(time.perf_counter() - _vae_started, 3)),
                    flush=True,
                )
            self.vae.decoder.to("cpu")
"""
    if new in source:
        return
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"Upstream VAE decode code changed: expected one exact patch target, found {count}. "
            "Do not continue with an unreviewed upstream revision."
        )
    path.write_text(source.replace(old, new), encoding="utf-8")


def patch_video_writer(utils_file: str | Path) -> None:
    """Replace torchvision's unavailable video encoder with OpenCV MP4 writing."""
    path = Path(utils_file)
    source = path.read_text(encoding="utf-8")
    expected_import = "from torchvision.io import write_video"
    if expected_import not in source:
        if "def save_to_mp4" in source and "cv2.VideoWriter" in source:
            return
        raise RuntimeError("Unexpected MimicMotion video writer source; refusing an unsafe patch.")
    source = source.replace(expected_import, "import cv2\nimport numpy as np")
    old_body = """def save_to_mp4(frames, save_path, fps=7):
    frames = frames.permute((0, 2, 3, 1))  # (f, c, h, w) to (f, h, w, c)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    write_video(save_path, frames, fps=fps)
"""
    new_body = """def save_to_mp4(frames, save_path, fps=7):
    frames = frames.detach().cpu().permute((0, 2, 3, 1)).numpy()
    if frames.dtype != np.uint8:
        if np.issubdtype(frames.dtype, np.floating) and frames.max(initial=0) <= 1.5:
            frames = frames * 255.0
        frames = np.clip(frames, 0, 255).astype(np.uint8)
    height, width = frames.shape[1:3]
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(save_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV could not create MP4: {save_path}")
    try:
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
"""
    if old_body not in source:
        raise RuntimeError("MimicMotion save_to_mp4 implementation changed; refusing patch.")
    path.write_text(source.replace(old_body, new_body), encoding="utf-8")


def patch_checkpoint_loader(loader_file: str | Path) -> None:
    """Use PyTorch's weights-only loader without the upstream invalid safe_globals call."""
    path = Path(loader_file)
    source = path.read_text(encoding="utf-8")
    old = """    # Implement safe globals whitelist
    if hasattr(torch.serialization, "safe_globals"):
        allowed_modules = ['torch', 'collections', '__main__', 'mimicmotion']
        with torch.serialization.safe_globals(*allowed_modules):
            checkpoint = torch.load(infer_config.ckpt_path, map_location="cpu", weights_only=True)
    else:
        checkpoint = torch.load(infer_config.ckpt_path, map_location="cpu", weights_only=True)
"""
    new = """    # MP Mandi compatibility: load tensor-only state dict using PyTorch's
    # restricted weights-only unpickler. The upstream safe_globals call passes
    # module-name strings as positional args, which breaks on current PyTorch.
    checkpoint = torch.load(
        infer_config.ckpt_path, map_location="cpu", weights_only=True
    )
"""
    if new in source:
        return
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"Unexpected MimicMotion checkpoint loader; expected one exact patch target, found {count}."
        )
    path.write_text(source.replace(old, new), encoding="utf-8")


def force_dwpose_cpu(detector_file: str | Path) -> None:
    """Run ONNX pose extraction on CPU so the T4 is reserved for MimicMotion."""
    path = Path(detector_file)
    source = path.read_text(encoding="utf-8")
    old = 'device = torch.device("cuda" if torch.cuda.is_available() else "cpu")'
    new = 'device = torch.device("cpu")  # MP Mandi: keep DWPose off the T4 GPU'
    if new in source:
        return
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"Unexpected DWPose device selector count: {count}")
    path.write_text(source.replace(old, new), encoding="utf-8")


def checkout_upstream(work_dir: Path) -> Path:
    repo_dir = work_dir / "MimicMotion"
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    run(["git", "init", str(repo_dir)])
    run(["git", "-C", str(repo_dir), "remote", "add", "origin", UPSTREAM_URL])
    run(["git", "-C", str(repo_dir), "fetch", "--depth=1", "origin", UPSTREAM_COMMIT])
    run(["git", "-C", str(repo_dir), "checkout", "--detach", "FETCH_HEAD"])
    actual = subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != UPSTREAM_COMMIT:
        raise RuntimeError(f"MimicMotion revision mismatch: {actual}")
    patch_cpu_vae_decode(repo_dir / "mimicmotion/pipelines/pipeline_mimicmotion.py")
    patch_video_writer(repo_dir / "mimicmotion/utils/utils.py")
    patch_checkpoint_loader(repo_dir / "mimicmotion/utils/loader.py")
    force_dwpose_cpu(repo_dir / "mimicmotion/dwpose/dwpose_detector.py")
    return repo_dir


def install_runtime_dependencies(repo_dir: Path) -> None:
    # Keep Kaggle's preinstalled torch/torchvision. These pins deliberately
    # satisfy both legacy diffusers.cached_download and Transformers' hub floor.
    run([
        sys.executable, "-m", "pip", "install", "--disable-pip-version-check",
        "diffusers==0.27.0", "transformers==4.46.3", "tokenizers==0.20.3",
        "huggingface_hub==0.25.2", "decord==0.6.0", "einops", "omegaconf",
        "onnxruntime", "--only-binary=tokenizers"
    ], cwd=repo_dir)
    # Stop before multi-GB weight downloads unless all imports work together.
    run([
        sys.executable, "-c",
        "import diffusers, transformers, huggingface_hub; "
        "from huggingface_hub import cached_download; "
        "print('DEPENDENCY_IMPORT_OK', diffusers.__version__, "
        "transformers.__version__, huggingface_hub.__version__)"
    ], cwd=repo_dir)


def download_weights(repo_dir: Path, cache_dir: Path) -> dict:
    from huggingface_hub import hf_hub_download, snapshot_download

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN is missing. Stable Video Diffusion XT 1.1 is a gated Hugging Face model; "
            "accept its license and provide an authenticated token through a secure runtime secret."
        )

    models = cache_dir / "models"
    models.mkdir(parents=True, exist_ok=True)
    svd_dir = models / "stable-video-diffusion-img2vid-xt-1-1"
    snapshot_download(
        repo_id=BASE_MODEL, local_dir=str(svd_dir),
        local_dir_use_symlinks=False, token=token
    )
    mimic_ckpt = hf_hub_download(
        repo_id=CHECKPOINT_REPO, filename="MimicMotion_1-1.pth",
        local_dir=str(models), token=token
    )
    pose_dir = models / "DWPose"
    pose_dir.mkdir(parents=True, exist_ok=True)
    pose_files = {}
    for filename in ("yolox_l.onnx", "dw-ll_ucoco_384.onnx"):
        pose_files[filename] = hf_hub_download(
            repo_id=POSE_REPO, filename=filename, local_dir=str(pose_dir), token=token
        )
    return {
        "base_model": str(svd_dir),
        "checkpoint": mimic_ckpt,
        "pose_models": pose_files,
    }


def write_inference_config(path: Path, video: Path, reference: Path,
                           output_fps: float, resolution: int = 576,
                           tile_frames: int = 16, tile_overlap: int = 6,
                           steps: int = 25, seed: int = 42) -> None:
    if tile_frames != 16 or tile_overlap != 6:
        raise ValueError("Initial MimicMotion candidate is pinned to upstream 16-frame/6-overlap tiling.")
    if tile_overlap >= tile_frames:
        raise ValueError("tile_overlap must be smaller than tile_frames.")
    content = f"""base_model_path: models/stable-video-diffusion-img2vid-xt-1-1
ckpt_path: models/MimicMotion_1-1.pth
test_case:
  - ref_video_path: {json.dumps(str(video))}
    ref_image_path: {json.dumps(str(reference))}
    num_frames: 16
    resolution: {int(resolution)}
    frames_overlap: 6
    num_inference_steps: {int(steps)}
    noise_aug_strength: 0.0
    guidance_scale: 2.0
    sample_stride: 1
    fps: {float(output_fps)}
    seed: {int(seed)}
"""
    path.write_text(content, encoding="utf-8")


def extract_generated_frames(video_path: Path, output_dir: Path,
                             expected_frames: int) -> int:
    import cv2

    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open MimicMotion output: {video_path}")
    count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            target = output_dir / f"{count:05d}.png"
            if not cv2.imwrite(str(target), frame):
                raise RuntimeError(f"Failed to write generated frame {count}")
            count += 1
    finally:
        cap.release()
    if count != expected_frames:
        raise RuntimeError(
            f"MimicMotion frame count mismatch: generated {count}, source expected {expected_frames}"
        )
    return count


def video_metadata(path: Path) -> tuple[float, int]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if fps <= 0 or frames <= 0:
        raise RuntimeError("Could not read source FPS/frame count.")
    return fps, frames


def run_candidate(video: Path, reference: Path, output_dir: Path,
                  work_dir: Path, resolution: int = 576) -> dict:
    """Run the upstream generation only; no masks/background/audio are fabricated."""
    video, reference = video.resolve(), reference.resolve()
    output_dir, work_dir = output_dir.resolve(), work_dir.resolve()
    if not video.is_file() or not reference.is_file():
        raise FileNotFoundError("Original video and selected real reference image are required.")
    fps, expected_frames = video_metadata(video)
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    repo_dir = checkout_upstream(work_dir)
    install_runtime_dependencies(repo_dir)

    # Download only after caller has passed the explicit preflight gate.
    # Download directly into the pinned checkout to avoid a second multi-GB copy.
    weights = download_weights(repo_dir, repo_dir)

    config = work_dir / "mp_mandi_mimicmotion.yaml"
    write_inference_config(config, video, reference, fps, resolution=resolution)
    raw_output = work_dir / "mimicmotion_output"
    raw_output.mkdir(parents=True, exist_ok=True)
    run([
        sys.executable, "inference.py",
        "--inference_config", str(config),
        "--output_dir", str(raw_output),
    ], cwd=repo_dir)
    generated = sorted(raw_output.glob("*.mp4"))
    if len(generated) != 1:
        raise RuntimeError(f"Expected exactly one generated MP4, found {len(generated)}")
    count = extract_generated_frames(generated[0], output_dir, expected_frames)
    return {
        "model": "Tencent MimicMotion 1.1",
        "upstream_commit": UPSTREAM_COMMIT,
        "source_fps": fps,
        "source_frame_count": expected_frames,
        "generated_frame_count": count,
        "generated_frames_dir": str(output_dir),
        "generated_video": str(generated[0]),
        "tile_frames": 16,
        "tile_overlap": 6,
        "vae_decode": "Kaggle T4 FP16 decode in 2-frame chunks; automatic CPU FP32 fallback on CUDA OOM",
        "limitations": [
            "one reference image only",
            "no original background/person mask",
            "no held-object mask or hand-object occlusion",
            "no original audio remux in this adapter",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output-frames", required=True)
    parser.add_argument("--work-dir", default="/kaggle/working/mp_mandi_mimicmotion")
    parser.add_argument("--resolution", type=int, default=576)
    args = parser.parse_args()
    result = run_candidate(
        Path(args.video), Path(args.reference), Path(args.output_frames),
        Path(args.work_dir), resolution=args.resolution
    )
    print("MIMICMOTION_RESULT=" + json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
