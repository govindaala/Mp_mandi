"""SAM2 box-prompt tracking for separately identified video regions."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable
import cv2
import numpy as np


def track_regions_with_boxes(
    frames_dir: str | Path,
    output_root: str | Path,
    regions: Iterable[dict],
    checkpoint: str | Path,
    config: str | Path,
) -> dict:
    """Track independently prompted regions from frame zero.

    regions entries: {"id": positive int, "name": str, "box_xyxy": [x1,y1,x2,y2]}.
    Missing propagated masks are treated as errors; no nearest-frame mask copying.
    """
    frames = sorted(Path(frames_dir).glob("*.jpg"))
    if not frames:
        raise RuntimeError("No extracted frames available for SAM2.")
    first = cv2.imread(str(frames[0]))
    if first is None:
        raise RuntimeError(f"Cannot read first frame: {frames[0]}")
    height, width = first.shape[:2]
    items = list(regions)
    if not items:
        raise ValueError("At least one person/object region is required.")
    ids = [int(item["id"]) for item in items]
    if any(value <= 0 for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Region IDs must be unique positive integers.")

    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    import torch
    from sam2.build_sam import build_sam2_video_predictor

    predictor = build_sam2_video_predictor(
        str(config), str(checkpoint),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    state = predictor.init_state(video_path=str(Path(frames_dir)))
    for item in items:
        box = np.asarray(item["box_xyxy"], dtype=np.float32)
        if box.shape != (4,):
            raise ValueError(f"Invalid box for {item.get('name', item['id'])}")
        x1, y1, x2, y2 = box.tolist()
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Box outside frame bounds for {item.get('name', item['id'])}")
        predictor.add_new_points_or_box(
            inference_state=state,
            frame_idx=0,
            obj_id=int(item["id"]),
            box=box,
        )

    written = {int(item["id"]): set() for item in items}
    with torch.inference_mode():
        for frame_idx, object_ids, logits in predictor.propagate_in_video(state):
            ids_here = [int(value) for value in object_ids]
            for item in items:
                object_id = int(item["id"])
                if object_id not in ids_here:
                    continue
                mask_index = ids_here.index(object_id)
                mask = (logits[mask_index] > 0).detach().cpu().numpy().squeeze().astype(np.uint8) * 255
                if mask.shape != (height, width):
                    mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
                region_dir = output / str(item.get("name") or f"region_{object_id}")
                region_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(region_dir / f"{int(frame_idx):05d}.png"), mask)
                written[object_id].add(int(frame_idx))

    predictor.reset_state(state)
    expected = set(range(len(frames)))
    report = {}
    for item in items:
        object_id = int(item["id"])
        missing = sorted(expected - written[object_id])
        if missing:
            raise RuntimeError(
                f"SAM2 lost region {item.get('name', object_id)} on {len(missing)} frames; "
                "manual correction/re-prompt is required."
            )
        report[str(item.get("name") or object_id)] = {
            "mask_dir": str(output / str(item.get("name") or f"region_{object_id}")),
            "frames": len(written[object_id]),
        }
    return {"frame_count": len(frames), "regions": report}
