"""Split a multi-view reference contact sheet into individual view images.

The selected MimicMotion upstream inference accepts one reference image only. For a five-view
sheet, the front-facing first panel is selected explicitly for that adapter;
the remaining panels are preserved as separate assets for future multi-view
identity fusion. No synthetic or generated reference is substituted.
"""
from __future__ import annotations

from pathlib import Path
from PIL import Image


def split_contact_sheet(
    image_path: str | Path,
    output_dir: str | Path,
    views: int = 5,
    panel_bounds: list[tuple[float, float]] | None = None,
) -> list[Path]:
    source = Path(image_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    if views < 1:
        raise ValueError("views must be at least 1")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    with Image.open(source) as opened:
        image = opened.convert("RGB")
        width, height = image.size
        if panel_bounds is None:
            # Equal-width panels are the safe default for evenly spaced sheets.
            bounds = [(i / views, (i + 1) / views) for i in range(views)]
        else:
            if len(panel_bounds) != views:
                raise ValueError("panel_bounds length must equal views")
            bounds = panel_bounds

        outputs: list[Path] = []
        for index, (left_ratio, right_ratio) in enumerate(bounds, start=1):
            if not (0 <= left_ratio < right_ratio <= 1):
                raise ValueError(f"Invalid panel bounds at view {index}")
            left = max(0, int(round(left_ratio * width)))
            right = min(width, int(round(right_ratio * width)))
            if right - left < 32:
                raise ValueError(f"Panel {index} is too narrow")
            panel = image.crop((left, 0, right, height))
            target = out / f"reference_view_{index:02d}.png"
            panel.save(target, format="PNG", optimize=True)
            outputs.append(target)
    return outputs


def select_single_reference(view_paths: list[str | Path], preferred_view: int = 1) -> Path:
    """Select one existing view for the current single-reference model contract."""
    if not view_paths:
        raise ValueError("No reference views supplied")
    if preferred_view < 1 or preferred_view > len(view_paths):
        raise ValueError("preferred_view is outside the available view range")
    selected = Path(view_paths[preferred_view - 1]).resolve()
    if not selected.is_file():
        raise FileNotFoundError(selected)
    return selected
