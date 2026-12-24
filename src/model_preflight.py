"""Preflight checks for the candidate video replacement model.

This module intentionally performs no downloads and launches no inference.
It prevents accidental Kaggle GPU spending before the selected backend has
passed hardware, storage, and model-file checks.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any


def read_model_config(path: str | Path = "config/replacement_model.json") -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    required = ("status", "model_family", "variant", "checkpoint_repository",
                "base_model_repository", "allow_gpu_launch")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"Model config missing fields: {', '.join(missing)}")
    return data


def inspect_runtime() -> dict[str, Any]:
    """Return GPU and free-disk facts without allocating GPU memory."""
    report: dict[str, Any] = {
        "cuda_available": False,
        "gpu_count": 0,
        "gpus": [],
        "free_disk_bytes": shutil.disk_usage("/").free,
    }
    try:
        import torch
        report["cuda_available"] = bool(torch.cuda.is_available())
        if report["cuda_available"]:
            report["gpu_count"] = torch.cuda.device_count()
            for index in range(report["gpu_count"]):
                props = torch.cuda.get_device_properties(index)
                report["gpus"].append({
                    "index": index,
                    "name": props.name,
                    "total_memory_bytes": int(props.total_memory),
                    "compute_capability": [int(props.major), int(props.minor)],
                })
    except Exception as exc:
        report["torch_error"] = repr(exc)
    return report


def evaluate_preflight(config: dict[str, Any], runtime: dict[str, Any],
                       required_free_disk_bytes: int = 20 * 1024**3) -> dict[str, Any]:
    """Fail closed until a tested adapter explicitly enables production runs."""
    reasons: list[str] = []
    if config.get("status") != "production_ready":
        reasons.append("Model is still marked as a candidate, not production-ready.")
    if not config.get("allow_gpu_launch", False):
        reasons.append("GPU launch is disabled in model configuration.")
    if not runtime.get("cuda_available", False):
        reasons.append("CUDA GPU is not available.")
    if runtime.get("free_disk_bytes", 0) < required_free_disk_bytes:
        reasons.append("Free disk is below the configured safety reserve.")
    gpus = runtime.get("gpus") or []
    if not gpus:
        reasons.append("No GPU details were detected.")

    # The upstream inference entrypoint defaults to BF16. NVIDIA T4 is
    # compute capability 7.5 and does not provide native BF16 tensor support.
    # An FP16 port may be possible, but it must be implemented and tested
    # before the config can safely select fp16.
    if config.get("upstream_default_precision") == "bfloat16":
        for gpu in gpus:
            capability = gpu.get("compute_capability") or []
            if len(capability) >= 2 and tuple(capability[:2]) < (8, 0):
                reasons.append(
                    "GPU lacks native BF16 support required by the upstream default; "
                    "an FP16 model port is not yet verified."
                )
                break

    if config.get("fp16_port_status") != "verified":
        if config.get("target_runtime") == "Kaggle T4 16GB":
            reasons.append("The FP16 adaptation for the target Kaggle T4 has not been verified.")

    if config.get("upstream_reference_image_count", 1) != 1:
        reasons.append("Unexpected upstream reference-image contract.")
    return {
        "ok": not reasons,
        "reasons": reasons,
        "model": config.get("model_family"),
        "variant": config.get("variant"),
        "runtime": runtime,
    }


if __name__ == "__main__":
    config = read_model_config()
    report = evaluate_preflight(config, inspect_runtime())
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        raise SystemExit("Preflight blocked; no model download or GPU inference was started.")
