"""Kaggle worker entrypoint.

The pinned MimicMotion inference adapter is present, but full source-person/
held-object masking and compositing are not yet production-ready. This entrypoint
fails closed before downloading weights until every end-to-end gate passes.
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
            "GPU inference blocked before model download. The MimicMotion adapter is not implemented "
            "and is not T4-verified; source-person/held-object masks, compositing, and frame alignment "
            "are also not production-verified."
        )

    # This is intentionally not wired until the generated-person mask, source-object
    # occlusion, and final payload contract are validated as one complete pipeline.
    raise RuntimeError(
        "All preflight flags were unexpectedly enabled, but the complete mask/composite "
        "payload runner is not wired. Refusing to spend GPU time on a partial output."
    )


if __name__ == "__main__":
    main()
