"""Fail-closed region planning for person and held-object masks.

Florence-2 supplies boxes; DWPose supplies wrist coordinates. Ambiguous or
unmatched detections are rejected rather than silently selecting the wrong
person/object. This module does not run either model itself.
"""
from __future__ import annotations

import math
from typing import Any, Iterable


def _person(detections: Iterable[dict[str, Any]], role: str) -> dict[str, Any]:
    people = [item for item in detections if str(item.get("label", "")).strip().lower() == "person"]
    if len(people) != 1:
        raise ValueError(
            f"Expected exactly one {role} person detection; found {len(people)}. "
            "Do not guess between multiple people."
        )
    return people[0]


def _box(item: dict[str, Any]) -> tuple[float, float, float, float]:
    values = item.get("box_xyxy")
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        raise ValueError(f"Detection {item.get('id')} has no valid box_xyxy.")
    x1, y1, x2, y2 = map(float, values)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
        raise ValueError(f"Detection {item.get('id')} has invalid box coordinates.")
    return x1, y1, x2, y2


def point_to_box_distance(point: tuple[float, float],
                          box: tuple[float, float, float, float]) -> float:
    x, y = map(float, point)
    x1, y1, x2, y2 = box
    dx = max(x1 - x, 0.0, x - x2)
    dy = max(y1 - y, 0.0, y - y2)
    return math.hypot(dx, dy)


def select_held_objects(
    detections: Iterable[dict[str, Any]],
    wrist_points: Iterable[tuple[float, float]],
    image_size: tuple[int, int],
    max_distance_ratio: float = 0.10,
    max_object_area_ratio: float = 0.50,
) -> list[dict[str, Any]]:
    """Choose the closest non-person detection to each visible wrist.

    Distance is measured from the wrist point to the nearest point on the
    candidate box. At most one object is selected per wrist; duplicates are
    collapsed when both hands hold the same object.
    """
    width, height = map(int, image_size)
    if width <= 0 or height <= 0:
        raise ValueError("image_size must contain positive width and height")
    if not (0 < max_distance_ratio <= 1):
        raise ValueError("max_distance_ratio must be in (0, 1]")
    if not (0 < max_object_area_ratio <= 1):
        raise ValueError("max_object_area_ratio must be in (0, 1]")
    wrists = [(float(x), float(y)) for x, y in wrist_points]
    if not wrists:
        raise ValueError("No visible DWPose wrist points; held-object detection cannot be trusted.")

    diagonal = math.hypot(width, height)
    max_distance = diagonal * max_distance_ratio
    candidates = []
    for item in detections:
        if str(item.get("label", "")).strip().lower() == "person":
            continue
        box = _box(item)
        x1, y1, x2, y2 = box
        area_ratio = ((x2 - x1) * (y2 - y1)) / float(width * height)
        if area_ratio > max_object_area_ratio:
            continue
        candidates.append((item, box))

    selected: dict[str, dict[str, Any]] = {}
    for wrist in wrists:
        ranked = sorted(
            ((point_to_box_distance(wrist, box), item) for item, box in candidates),
            key=lambda pair: pair[0],
        )
        if not ranked or ranked[0][0] > max_distance:
            continue
        distance, item = ranked[0]
        selected[str(item.get("id"))] = {
            **item,
            "wrist_distance_px": round(distance, 2),
        }
    if not selected:
        raise ValueError(
            "No detected object is close enough to either wrist. "
            "Held-object mask planning is blocked; do not silently omit the object."
        )
    return list(selected.values())


def build_region_plan(
    source_detections: Iterable[dict[str, Any]],
    generated_detections: Iterable[dict[str, Any]],
    source_wrist_points: Iterable[tuple[float, float]],
    source_image_size: tuple[int, int],
    max_hand_object_distance_ratio: float = 0.10,
) -> dict[str, Any]:
    """Create SAM2 box prompts for source objects and generated-person mask."""
    source_items = list(source_detections)
    generated_items = list(generated_detections)
    source_person = _person(source_items, "source-video")
    generated_person = _person(generated_items, "generated-video")
    held_objects = select_held_objects(
        source_items, source_wrist_points, source_image_size,
        max_distance_ratio=max_hand_object_distance_ratio,
    )
    source_regions = [{
        "id": 1, "name": "source_person",
        "box_xyxy": _box(source_person),
    }]
    object_regions = []
    for index, item in enumerate(held_objects, start=2):
        region = {
            "id": index,
            "name": f"held_object_{index - 1}",
            "label": str(item.get("label", "object")),
            "box_xyxy": _box(item),
            "wrist_distance_px": item["wrist_distance_px"],
        }
        source_regions.append(region)
        object_regions.append(region)
    return {
        "source_regions": source_regions,
        "generated_regions": [{
            "id": 1, "name": "generated_person",
            "box_xyxy": _box(generated_person),
        }],
        "held_objects": object_regions,
        "selection_policy": "exactly-one-person; nearest-nonperson-box-to-visible-wrists",
        "warning": (
            "Box proximity is an automatic proposal, not proof of hand-object contact. "
            "Inspect sampled masks before enabling final compositing."
        ),
    }
