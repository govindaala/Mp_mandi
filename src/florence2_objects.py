"""Florence-2 object discovery for sampled video frames.

Florence proposes boxes and labels only. A human/job policy must resolve
ambiguous targets before SAM2 tracking; this module never guesses which of
several people is the intended subject.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def detect_objects(image_path: str | Path, model_id: str = "microsoft/Florence-2-base",
                   device: str | None = None) -> dict[str, Any]:
    try:
        import torch
        from PIL import Image
        from transformers import AutoProcessor, Florence2ForConditionalGeneration
    except ImportError as exc:
        raise RuntimeError(
            "Florence-2 dependencies missing. Install transformers, einops, timm, "
            "Pillow and a compatible PyTorch build."
        ) from exc

    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    image = Image.open(path).convert("RGB")
    selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if selected_device.startswith("cuda") else torch.float32
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = Florence2ForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=dtype, trust_remote_code=True
    ).to(selected_device).eval()
    task = "<OD>"
    inputs = processor(text=task, images=image, return_tensors="pt")
    inputs = {key: value.to(selected_device) if hasattr(value, "to") else value
              for key, value in inputs.items()}
    with torch.inference_mode():
        generated = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            num_beams=3,
        )
    decoded = processor.batch_decode(generated, skip_special_tokens=False)[0]
    parsed = processor.post_process_generation(
        decoded, task=task, image_size=(image.width, image.height)
    )[task]
    boxes = parsed.get("bboxes", [])
    labels = parsed.get("labels", [])
    detections = []
    for index, box in enumerate(boxes):
        if len(box) != 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in box]
        x1, x2 = sorted((max(0.0, min(image.width, x1)), max(0.0, min(image.width, x2))))
        y1, y2 = sorted((max(0.0, min(image.height, y1)), max(0.0, min(image.height, y2))))
        if x2 <= x1 or y2 <= y1:
            continue
        detections.append({
            "id": index + 1,
            "label": str(labels[index]) if index < len(labels) else "unknown",
            "box_xyxy": [x1, y1, x2, y2],
            "area": (x2 - x1) * (y2 - y1),
        })
    del model, processor
    if selected_device.startswith("cuda"):
        torch.cuda.empty_cache()
    return {
        "image": str(path),
        "image_size": [image.width, image.height],
        "model": model_id,
        "detections": detections,
        "selection_required": True,
        "warning": "Choose the intended person and each held object explicitly when detections are ambiguous.",
    }


def choose_largest_detection(detections: list[dict[str, Any]], label: str) -> dict[str, Any]:
    """Convenience only; caller must opt in to this deterministic heuristic."""
    candidates = [item for item in detections if item["label"].strip().lower() == label.strip().lower()]
    if not candidates:
        raise ValueError(f"No detection found for label: {label}")
    return max(candidates, key=lambda item: item["area"])
