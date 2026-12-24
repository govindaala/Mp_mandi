# Single-person video replacement — research and pipeline workspace

This repository is being rebuilt around a replacement model that can run within the available Kaggle GPU and storage limits.

## Current status

- The previous WAN 2.2 Animate / ComfyUI implementation has been removed.
- No replacement model is installed or launchable yet.
- No Kaggle GPU job is started by this repository at this stage.
- The replacement model must be validated for GPU memory, disk footprint, multi-reference identity consistency, pose and hand/object interaction before a new upload workflow is enabled.

## Reusable infrastructure

- `src/gpu_batch_manager.py` — sequential stage execution, checkpoints, resume support and GPU cache cleanup.
- `src/render_video.py` — CPU-side FFmpeg frame rendering and original-audio remuxing.
- `src/sam2_tracking.py` — SAM 2.1 video mask tracking utility.
- `src/video_composite.py` — mask compositing and original-audio restoration utility.

The mask and compositing helpers are retained as general utilities; they are not a replacement-generation pipeline by themselves.

## Validation policy

Do not launch Kaggle GPU inference until the selected model, required weights, dependency set, disk usage, GPU memory strategy and output handoff have been checked end to end.
