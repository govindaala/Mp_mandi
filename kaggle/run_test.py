"""Kaggle worker entrypoint.

The previous One-to-All/Wan2.x runner is retired. This entrypoint intentionally
fails before downloading weights until a pinned MimicMotion adapter, CPU VAE
decode path, and frame-alignment tests are implemented and approved.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from src.model_preflight import read_model_config, evaluate_preflight, inspect_runtime


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--reference-sheet", required=True)
    parser.add_argument("--output", default="/kaggle/working/mp_mandi_result.mp4")
    parser.add_argument("--skip-install", action="store_true")
    args = parser.parse_args()

    video = Path(args.video)
    sheet = Path(args.reference_sheet)
    if not video.is_file() or not sheet.is_file():
        raise FileNotFoundError("Both original source video and reference sheet are required.")

    config = read_model_config()
    report = evaluate_preflight(config, inspect_runtime())
    print("MODEL_PREFLIGHT=" + json.dumps(report, indent=2), flush=True)
    if not report["ok"]:
        raise RuntimeError(
            "GPU inference blocked before any model download. "
            "MimicMotion adapter/CPU-VAE/frame mapping are not production-ready."
        )

    # Deliberately fail closed until the real adapter is added and tested.
    raise RuntimeError("Preflight passed, but no production MimicMotion inference adapter is installed.")


if __name__ == "__main__":
    main()
