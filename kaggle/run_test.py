"""Kaggle worker: short MimicMotion model-only T4 smoke test.

This test measures whether the pinned generator can run. It does not claim
person replacement, object preservation, background compositing or final MP4.
"""
from __future__ import annotations
import argparse
import json
import subprocess
import time
from pathlib import Path

from src.model_preflight import (
    read_model_config, inspect_runtime, evaluate_preflight,
    evaluate_candidate_smoke_preflight,
)


def run_smoke(video: Path, sheet: Path, output: Path, work: Path, frames: int) -> dict:
    from src.reference_views import split_contact_sheet, select_single_reference
    # Load this repository-local adapter by file path. Kaggle's preinstalled
    # `kaggle` package shadows the repository's `kaggle/` directory as a package.
    import importlib.util
    adapter_path = Path(__file__).resolve().with_name("mimicmotion_adapter.py")
    spec = importlib.util.spec_from_file_location("mp_mandi_mimicmotion_adapter", adapter_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load repository adapter: {adapter_path}")
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    run_candidate = adapter.run_candidate

    if frames < 16:
        raise ValueError("Smoke test must include at least 16 source frames.")
    output.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    clip = work / "smoke_source.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-i", str(video), "-frames:v", str(frames),
        "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
        "-pix_fmt", "yuv420p", str(clip)
    ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    views = split_contact_sheet(sheet, work / "reference_views", views=5)
    selected = select_single_reference(views, preferred_view=1)
    started = time.time()
    result = run_candidate(clip, selected, output / "generated_frames", work / "mimicmotion")
    result["elapsed_seconds"] = round(time.time() - started, 2)
    result["smoke_source_frames"] = frames
    result["selected_reference"] = str(selected)
    result["test_scope"] = "generator-only; not a final replacement video"
    manifest = output / "smoke_test_manifest.json"
    manifest.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--reference-sheet", required=True)
    parser.add_argument("--output-frames", default="/kaggle/working/mp_mandi_smoke")
    parser.add_argument("--work-dir", default="/kaggle/working/mp_mandi_smoke_work")
    parser.add_argument("--smoke-frames", type=int, default=32)
    parser.add_argument("--candidate-smoke-test", action="store_true")
    args = parser.parse_args()
    video, sheet = Path(args.video), Path(args.reference_sheet)
    if not video.is_file() or not sheet.is_file():
        raise FileNotFoundError("Original source video and reference sheet are required.")
    config = read_model_config()
    runtime = inspect_runtime()
    if args.candidate_smoke_test:
        report = evaluate_candidate_smoke_preflight(
            config, runtime, hf_token_present=bool(__import__("os").environ.get("HF_TOKEN"))
        )
    else:
        report = evaluate_preflight(config, runtime)
    print("MODEL_PREFLIGHT=" + json.dumps(report, indent=2), flush=True)
    if not report["ok"]:
        raise RuntimeError("Kaggle GPU run blocked before model download: " + "; ".join(report["reasons"]))
    if not args.candidate_smoke_test:
        raise RuntimeError("Full replacement pipeline is not ready; use only the separately gated candidate smoke test.")
    result = run_smoke(video, sheet, Path(args.output_frames), Path(args.work_dir), args.smoke_frames)
    print("MIMICMOTION_SMOKE_RESULT=" + json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
