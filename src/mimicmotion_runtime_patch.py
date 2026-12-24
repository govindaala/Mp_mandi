"""Runtime patches for the pinned Tencent MimicMotion pipeline.

The upstream pipeline sends the VAE decoder back to the inference device after
U-Net denoising. On a 16GB Kaggle T4 this can exceed available VRAM. This patch
keeps the entire VAE on CPU in FP32 and decodes a small number of frames at a
time. It is implemented but still requires a Kaggle T4 smoke test.
"""
from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


def cpu_fp32_decode_latents(self, latents: Any, num_frames: int,
                            decode_chunk_size: int = 2) -> Any:
    import torch
    if decode_chunk_size < 1:
        raise ValueError("decode_chunk_size must be positive")
    # Keep both post-quant convolution and temporal decoder on CPU. Moving only
    # decoder would leave part of AutoencoderKLTemporalDecoder on the GPU.
    self.vae.to(device="cpu", dtype=torch.float32)
    latents = latents.detach().to(device="cpu", dtype=torch.float32).flatten(0, 1)
    latents = latents / float(self.vae.config.scaling_factor)
    forward_fn = self.vae._orig_mod.forward if hasattr(self.vae, "_orig_mod") else self.vae.forward
    accepts_num_frames = "num_frames" in inspect.signature(forward_fn).parameters
    decoded = []
    with torch.inference_mode():
        for start in range(0, latents.shape[0], decode_chunk_size):
            chunk = latents[start:start + decode_chunk_size]
            kwargs = {"num_frames": int(chunk.shape[0])} if accepts_num_frames else {}
            frame = self.vae.decode(chunk, **kwargs).sample
            decoded.append(frame.detach().to(device="cpu", dtype=torch.float32))
    frames = torch.cat(decoded, dim=0)
    if frames.shape[0] != num_frames:
        raise RuntimeError(f"CPU VAE decoded {frames.shape[0]} frames; expected {num_frames}.")
    frames = frames.reshape(-1, num_frames, *frames.shape[1:]).permute(0, 2, 1, 3, 4)
    return frames.contiguous()


def install_cpu_fp32_vae_decode_patch(pipeline, decode_chunk_size: int = 2) -> None:
    """Patch one instantiated MimicMotion pipeline before its first inference."""
    if decode_chunk_size < 1:
        raise ValueError("decode_chunk_size must be positive")
    pipeline.decode_latents = cpu_fp32_decode_latents.__get__(pipeline, type(pipeline))
    pipeline._mp_mandi_decode_chunk_size = int(decode_chunk_size)


def apply_upstream_cpu_decode_patch(upstream_root: str) -> str:
    """Patch pinned upstream source to prevent moving the VAE decoder back to CUDA."""
    from pathlib import Path
    pipeline_file = Path(upstream_root) / "mimicmotion" / "pipelines" / "pipeline_mimicmotion.py"
    if not pipeline_file.is_file():
        raise FileNotFoundError(f"Pinned MimicMotion pipeline not found: {pipeline_file}")
    source = pipeline_file.read_text(encoding="utf-8")
    original = "            self.vae.decoder.to(device)\\n"
    replacement = '            self.vae.to(device="cpu", dtype=torch.float32)\\n'
    if replacement in source:
        return "already_patched"
    if source.count(original) != 1:
        raise RuntimeError("Pinned MimicMotion source no longer matches the expected VAE decoder call.")
    pipeline_file.write_text(source.replace(original, replacement), encoding="utf-8")
    return "patched"


def validate_tile_configuration(num_frames: int, tile_size: int = 8,
                                requested_overlap: int = 2) -> list[list[int]]:
    """Mirror upstream tile-index construction and fail before inference on edge cases."""
    if num_frames < 2:
        raise ValueError("num_frames must be at least 2")
    if tile_size < 2:
        raise ValueError("tile_size must be at least 2")
    if requested_overlap < 0 or requested_overlap >= tile_size - 1:
        raise ValueError("requested_overlap must be non-negative and smaller than tile_size - 1")
    # Upstream always prepends reference frame 0; compensate by adding one slot.
    upstream_overlap = requested_overlap + 1
    indices = [
        [0, *range(i + 1, min(i + tile_size, num_frames))]
        for i in range(0, num_frames - tile_size + 1, tile_size - upstream_overlap)
    ]
    if not indices:
        raise ValueError(
            f"Upstream MimicMotion requires at least tile_size={tile_size} frames; "
            f"received num_frames={num_frames}."
        )
    if indices[-1][-1] < num_frames - 1:
        indices.append([0, *range(num_frames - tile_size + 1, num_frames)])
    return indices
