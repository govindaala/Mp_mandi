"""GitHub CPU finalization for the Kaggle inference payload."""
from __future__ import annotations
import argparse
import json
import subprocess
from pathlib import Path

from src.render_video import render
from src.video_composite import composite_video


def main() -> None:
    p=argparse.ArgumentParser()
    p.add_argument("--payload", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--output", default="final_replacement.mp4")
    a=p.parse_args()
    payload=Path(a.payload).resolve()
    source=Path(a.source).resolve()
    output=Path(a.output).resolve()
    manifest_path=payload/"result_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Kaggle result_manifest.json is missing.")
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    frames=payload/"generated_frames"
    person=payload/"person_masks"
    obj=payload/"held_object_masks"
    count=int(manifest["frame_count"])
    if count < 1:
        raise ValueError("Kaggle manifest has no generated frames.")
    # Render generated frame sequence on GitHub CPU, matching source FPS.
    generated_video=output.with_name(output.stem+"_generated.mp4")
    render(str(frames), str(source), str(generated_video), fps=float(manifest["fps"]))
    composite_video(
        original_video=source,
        generated_video=generated_video,
        mask_dir=person,
        output_video=output,
        original_audio_video=source,
        object_mask_dirs={"held_object":obj},
    )
    generated_video.unlink(missing_ok=True)
    probe=subprocess.run(
        ["ffprobe","-v","error","-show_entries","format=duration:stream=width,height,avg_frame_rate,codec_type",
         "-of","json",str(output)],text=True,capture_output=True,check=True)
    details=json.loads(probe.stdout)
    print(json.dumps({"output":str(output),"bytes":output.stat().st_size,"probe":details},indent=2))
    if output.stat().st_size < 100_000:
        raise RuntimeError("Final rendered MP4 is unexpectedly small.")

if __name__=="__main__":
    main()
