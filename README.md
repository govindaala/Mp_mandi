# Single-person video replacement — research and pipeline workspace

This repository is being rebuilt around a replacement model that can run within the available Kaggle GPU and storage limits.

## Current status

- The previous WAN 2.2 Animate / ComfyUI implementation has been removed from the active production path.
- Candidate backend researched: One-to-All Animation 1.3B_2, using the Wan2.1 T2V 1.3B base model (not Wan2.2 Animate).
- Upstream code audit found important blockers: its 1.3B inference entrypoint defaults to BF16, shows a single reference image, and uses 81-frame chunks with 5-frame overlap.
- Kaggle T4 is compute capability 7.5; native BF16 support is not available there. An FP16 adaptation is possible only as a development task and is not yet implemented or tested.
- The model's use of multiple reference images, preservation of held objects, and exact background preservation are not proven by the upstream entrypoint.
- `config/replacement_model.json` records these constraints and keeps GPU launch disabled.
- `src/model_preflight.py` checks runtime and free disk without downloading weights or allocating GPU memory; it now explicitly blocks the upstream BF16 default on pre-Ampere GPUs and blocks an unverified T4 FP16 port.
- No Kaggle GPU job or model download is started by this repository at this stage.

## Reusable infrastructure

- `src/gpu_batch_manager.py` — sequential stage execution, checkpoints, resume support and GPU cache cleanup; its 8-frame/2-overlap helper is not the upstream model's current chunking scheme.
- `src/render_video.py` — CPU-side FFmpeg frame rendering and original-audio remuxing.
- `src/sam2_tracking.py` — SAM 2.1 video mask tracking utility.
- `src/video_composite.py` — mask compositing and original-audio restoration utility.
- `src/job_inputs.py` — validates source video/reference images and packages a durable job manifest; it does not start inference.

The input packager, mask tracking and compositing helpers are reusable pipeline components; they are not a replacement-generation pipeline by themselves. The public upload page and model adapter remain blocked until a T4-compatible precision path, reference-image strategy, object interaction, background compositing and actual output handoff are validated.

## Validation policy

Do not launch Kaggle GPU inference until the selected model, required weights, dependency set, disk usage, GPU memory strategy and output handoff have been checked end to end.

## Upstream audit references

- One-to-All source: https://github.com/ssj9596/One-to-All-Animation
- 1.3B inference entrypoint: https://github.com/ssj9596/One-to-All-Animation/blob/main/video-generation/inference_1.3b.py
- Upstream README showcase: https://github.com/ssj9596/One-to-All-Animation#-showcase
