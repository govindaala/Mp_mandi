from pathlib import Path
import cv2
import numpy as np
import torch

def extract_frames(video_path, frames_dir):
    out = Path(frames_dir); out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path)); count = 0
    if not cap.isOpened(): raise RuntimeError(f"Cannot open video: {video_path}")
    while True:
        ok, frame = cap.read()
        if not ok: break
        cv2.imwrite(str(out / f"{count:05d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        count += 1
    cap.release()
    if count == 0: raise RuntimeError("No frames extracted.")
    return count

def track_selected_person(frames_dir, output_mask_dir, x, y, checkpoint, config):
    from sam2.build_sam import build_sam2_video_predictor
    frames = sorted(Path(frames_dir).glob("*.jpg"))
    if not frames: raise RuntimeError("No frames available for SAM2.")
    first = cv2.imread(str(frames[0])); h, w = first.shape[:2]
    x, y = int(x), int(y)
    if not (0 <= x < w and 0 <= y < h): raise ValueError(f"Point must be within 0..{w-1}, 0..{h-1}.")
    out = Path(output_mask_dir); out.mkdir(parents=True, exist_ok=True)
    predictor = build_sam2_video_predictor(config, checkpoint, device="cuda" if torch.cuda.is_available() else "cpu")
    state = predictor.init_state(video_path=str(frames_dir))
    predictor.add_new_points_or_box(inference_state=state, frame_idx=0, obj_id=1,
        points=np.array([[x, y]], dtype=np.float32), labels=np.array([1], dtype=np.int32))
    saved = set()
    with torch.inference_mode():
        for frame_idx, object_ids, logits in predictor.propagate_in_video(state):
            ids = list(object_ids)
            if 1 not in ids: continue
            mask = (logits[ids.index(1)] > 0).detach().cpu().numpy().squeeze().astype(np.uint8) * 255
            if mask.shape != (h, w): mask = cv2.resize(mask, (w,h), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(out / f"{int(frame_idx):05d}.png"), mask); saved.add(int(frame_idx))
    if not saved: raise RuntimeError("SAM2 produced no masks.")
    # Fill gaps from nearest known mask; this is a fallback, not true occlusion reasoning.
    for i in range(len(frames)):
        p = out / f"{i:05d}.png"
        if not p.exists():
            nearest = min(saved, key=lambda n: abs(n-i))
            image = cv2.imread(str(out / f"{nearest:05d}.png"), cv2.IMREAD_GRAYSCALE)
            cv2.imwrite(str(p), image)
    predictor.reset_state(state)
    return len(frames)
