# Single-person video replacement — research and pipeline workspace

This repository is being rebuilt around a replacement model that can run within the available Kaggle GPU and storage limits.

## Current status

- The previous WAN 2.2 Animate / ComfyUI implementation has been removed.
- Candidate backend selected: One-to-All Animation 1.3B_2, using the Wan2.1 T2V 1.3B base model (not Wan2.2 Animate).
- The candidate is not production-ready: multi-reference identity consistency, hand/object interaction, background preservation and T4 precision still require validation.
- `config/replacement_model.json` records the candidate and keeps GPU launch disabled.
- `src/model_preflight.py` checks runtime and free disk without downloading weights or allocating GPU memory; it fails closed until the model is explicitly validated.
- No Kaggle GPU job or model download is started by this repository at this stage.

## Reusable infrastructure

- `src/gpu_batch_manager.py` — sequential stage execution, checkpoints, resume support and GPU cache cleanup.
- `src/render_video.py` — CPU-side FFmpeg frame rendering and original-audio remuxing.
- `src/sam2_tracking.py` — SAM 2.1 video mask tracking utility.
- `src/video_composite.py` — mask compositing and original-audio restoration utility.
- `src/job_inputs.py` — validates source video/reference images and packages a durable job manifest; it does not start inference.

The input packager, mask tracking and compositing helpers are reusable pipeline components; they are not a replacement-generation pipeline by themselves. The public upload page and model adapter remain blocked until single-/multi-reference behavior, object interaction and the actual output handoff are validated.

## Validation policy

Do not launch Kaggle GPU inference until the selected model, required weights, dependency set, disk usage, GPU memory strategy and output handoff have been checked end to end.
