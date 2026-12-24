"""Low-memory MimicMotion helpers; importing this module does not require PyTorch."""
from __future__ import annotations

import inspect
from typing import Any


def cpu_fp32_decode_latents(self, latents: Any, num_frames: int,
                            decode_chunk_size: int = 2) -> Any:
    """Decode VAE frames on CPU FP32 in bounded chunks."""
    import torch
    if decode_chunk_size < 1:
        raise ValueError("decode_chunk_size must be positive")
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
    return frames.reshape(-1, num_frames, *frames.shape[1:]).permute(0, 2, 1, 3, 4).contiguous()


def install_cpu_fp32_vae_decode_patch(pipeline, decode_chunk_size: int = 2) -> None:
    if decode_chunk_size < 1:
        raise ValueError("decode_chunk_size must be positive")
    pipeline.decode_latents = cpu_fp32_decode_latents.__get__(pipeline, type(pipeline))
    pipeline._mp_mandi_decode_chunk_size = int(decode_chunk_size)


def validate_tile_configuration(num_frames: int, tile_size: int = 8,
                                requested_overlap: int = 2) -> list[list[int]]:
    """Mirror upstream tile indexing; account for the fixed reference-frame anchor."""
    if num_frames < 2:
        raise ValueError("num_frames must be at least 2")
    if tile_size < 2:
        raise ValueError("tile_size must be at least 2")
    if requested_overlap < 0 or requested_overlap >= tile_size - 1:
        raise ValueError("requested_overlap must be non-negative and smaller than tile_size - 1")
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
