"""Fail-closed preflight for the selected MimicMotion candidate.

No model downloads, CUDA allocations, or inference are performed here.
"""
from __future__ import annotations
import json
import shutil
from pathlib import Path
from typing import Any


def read_model_config(path: str | Path = "config/replacement_model.json") -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    required = ("status", "model_family", "variant", "checkpoint_repository",
                "base_model_repository", "allow_gpu_launch", "production_adapter_status", "person_object_mask_status", "compositing_status", "hf_access_status", "license_review_status")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"Model config missing fields: {', '.join(missing)}")
    return data


def inspect_runtime() -> dict[str, Any]:
    report: dict[str, Any] = {"cuda_available": False, "gpu_count": 0, "gpus": [],
                              "free_disk_bytes": shutil.disk_usage("/").free}
    try:
        import torch
        report["cuda_available"] = bool(torch.cuda.is_available())
        if report["cuda_available"]:
            report["gpu_count"] = torch.cuda.device_count()
            for index in range(report["gpu_count"]):
                props = torch.cuda.get_device_properties(index)
                report["gpus"].append({"index": index, "name": props.name,
                    "total_memory_bytes": int(props.total_memory),
                    "compute_capability": [int(props.major), int(props.minor)]})
    except Exception as exc:
        report["torch_error"] = repr(exc)
    return report


def evaluate_preflight(config: dict[str, Any], runtime: dict[str, Any],
                       required_free_disk_bytes: int = 30 * 1024**3) -> dict[str, Any]:
    reasons: list[str] = []
    if config.get("status") != "production_ready":
        reasons.append("MimicMotion is selected for evaluation but is not production-ready.")
    if not config.get("allow_gpu_launch", False):
        reasons.append("GPU launch is disabled in model configuration.")
    if config.get("production_adapter_status") != "verified":
        reasons.append("MimicMotion adapter and CPU VAE decode are implemented but not runtime-verified.")
    if config.get("person_object_mask_status") != "verified":
        reasons.append("Source-person and held-object masks are not integrated and visually verified.")
    if config.get("compositing_status") != "verified":
        reasons.append("Original-background compositing and hand/object occlusion are not visually verified.")
    if config.get("hf_access_status") != "verified":
        reasons.append("Gated Stable Video Diffusion model access/token provisioning is not verified.")
    if not runtime.get("cuda_available", False):
        reasons.append("CUDA GPU is not available.")
    if runtime.get("free_disk_bytes", 0) < required_free_disk_bytes:
        reasons.append("Free disk is below the 30 GiB safety reserve for SVD, MimicMotion and pose assets.")
    if not (runtime.get("gpus") or []):
        reasons.append("No GPU details were detected.")
    if config.get("model_family") == "Tencent MimicMotion":
        if config.get("precision") != "float16":
            reasons.append("MimicMotion candidate must use the upstream FP16 inference path.")
        if config.get("upstream_tile_frames") != 16:
            reasons.append("The first T4 candidate must use 16-frame U-Net tiles.")
        if config.get("vae_decode_device") != "cpu_fp32":
            reasons.append("The VAE decoder must use the CPU FP32 fallback for the initial T4 candidate.")
        if config.get("multi_view_reference_fusion") != "not_supported_by_official_inference_entrypoint":
            reasons.append("Reference-image contract changed; re-audit upstream before launch.")
        if config.get("project_batching_compatible") not in ("verified", "code_path_added_unverified"):
            reasons.append("The requested 8-frame/2-overlap batching code is not present.")
    return {"ok": not reasons, "reasons": reasons, "model": config.get("model_family"),
            "variant": config.get("variant"), "runtime": runtime}


if __name__ == "__main__":
    config = read_model_config()
    report = evaluate_preflight(config, inspect_runtime())
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        raise SystemExit("Preflight blocked; no model download or GPU inference was started.")


def evaluate_candidate_smoke_preflight(config: dict[str, Any], runtime: dict[str, Any],
                                       hf_token_present: bool,
                                       required_free_disk_bytes: int = 30 * 1024**3) -> dict[str, Any]:
    """Permit a short model-only T4 fit test without claiming the full pipeline is ready."""
    reasons: list[str] = []
    if config.get("model_family") != "Tencent MimicMotion":
        reasons.append("The smoke-test runner only supports the pinned MimicMotion candidate.")
    if config.get("upstream_revision") != "6907bdcc259a6a048d41a365e840d22274f9256c":
        reasons.append("MimicMotion upstream revision is not pinned to the reviewed commit.")
    if not hf_token_present:
        reasons.append("HF_TOKEN is missing; Stable Video Diffusion XT 1.1 model access is required.")
    if not runtime.get("cuda_available", False):
        reasons.append("CUDA GPU is not available.")
    gpus = runtime.get("gpus") or []
    if not gpus:
        reasons.append("No GPU details were detected.")
    elif not any("T4" in str(gpu.get("name", "")).upper() for gpu in gpus):
        reasons.append("This smoke test is intended for Kaggle NVIDIA T4; detected GPU differs.")
    if runtime.get("free_disk_bytes", 0) < required_free_disk_bytes:
        reasons.append("Free disk is below the 30 GiB safety reserve.")
    return {"ok": not reasons, "reasons": reasons,
            "model": config.get("model_family"), "runtime": runtime,
            "test_scope": "short model-only generation; no masks/composite/final video"}
