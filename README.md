# Single-person video replacement — research and pipeline workspace

This repository is being rebuilt around a replacement model that can run within the available Kaggle GPU and storage limits.

## Current status

- The previous WAN 2.2 Animate / ComfyUI implementation has been removed from the active production path.
- Candidate backend researched: One-to-All Animation 1.3B_2, using the Wan2.1 T2V 1.3B base model (not Wan2.2 Animate).
- Upstream code audit found important blockers: its 1.3B inference entrypoint defaults to BF16, takes one reference image, and uses 81-frame chunks with 5-frame overlap.
- The transformer has a PyTorch scaled-dot-product-attention fallback when FlashAttention is unavailable. This makes an FP16 T4 port plausible, but does not prove that all model components work in FP16; the full pipeline remains untested.
- Kaggle T4 is compute capability 7.5; native BF16 support is not available there. An FP16 adaptation is not yet implemented or tested.
- The upstream script saves generated frames as PNGs, but its MP4 is a side-by-side comparison preview, not a clean final video. It does not restore the original source audio. The production adapter must take the generated PNG sequence into our FFmpeg renderer and remux the source audio.
- The model's use of multiple reference images, preservation of held objects, and exact background preservation are not proven by the upstream entrypoint.
- `config/replacement_model.json` records these constraints and keeps GPU launch disabled.
- `src/model_preflight.py` checks runtime and free disk without downloading weights or allocating GPU memory; it blocks the upstream BF16 default on pre-Ampere GPUs and blocks an unverified T4 FP16 port.
- No Kaggle GPU job or model download is started by this repository at this stage.

## Reusable infrastructure

- `src/gpu_batch_manager.py` — sequential stage execution, checkpoints, resume support and GPU cache cleanup; its 8-frame/2-overlap helper is not connected to the upstream model's 81-frame/5-overlap chunking.
- `src/render_video.py` — CPU-side FFmpeg frame rendering and original-audio remuxing; intended to consume the model's raw PNG sequence, not its side-by-side preview MP4.
- `src/sam2_tracking.py` — SAM 2.1 video mask tracking utility.
- `src/video_composite.py` — mask compositing and original-audio restoration utility.
- `src/job_inputs.py` — validates source video/reference images and packages a durable job manifest; it does not start inference.

The input packager, mask tracking and compositing helpers are reusable pipeline components; they are not a replacement-generation pipeline by themselves. The public upload page and model adapter remain blocked until a T4-compatible precision path, reference-image strategy, object interaction, background compositing and actual output handoff are validated.

## Validation policy

Do not launch Kaggle GPU inference until the selected model, required weights, dependency set, disk usage, GPU memory strategy and output handoff have been checked end to end.

## Upstream audit references

- One-to-All source: https://github.com/ssj9596/One-to-All-Animation
- 1.3B inference entrypoint: https://github.com/ssj9596/One-to-All-Animation/blob/main/video-generation/inference_1.3b.py
- Transformer attention fallback: https://github.com/ssj9596/One-to-All-Animation/blob/main/video-generation/opensora/model_variants/wanx_diffusers_src/transformer_wan_refextractor_2d_controlnet_last_prefix.py
- Pipeline: https://github.com/ssj9596/One-to-All-Animation/blob/main/video-generation/opensora/sample/pipeline_wanx_vhuman_tokenreplace.py
- Upstream README showcase: https://github.com/ssj9596/One-to-All-Animation#-showcase


## Output integrity checks

- `src/output_validation.py` checks that generated PNG frames start at zero, are numbered without gaps, and match the expected source frame count when supplied.
- `src/render_video.py` now refuses to render an incomplete or incorrectly numbered frame sequence and counts source frames with FFprobe before encoding.
- These checks protect the final render from silently producing a shorter video when a generated frame is missing. They do not validate visual identity, object interaction, or temporal quality.


## Experimental One-to-All adapter (GPU launch remains disabled)

- `src/one_to_all_adapter.py` now contains an experimental adapter for the One-to-All 1.3B_2 inference entrypoint. It selects FP16 at the upstream model-construction boundary, rather than merely defining an unused precision helper.
- The adapter requires the exact upstream Git revision `b3c9d886c93c43e767b995e93968708ee2d410cb`; it refuses to run against a different checkout.
- Preprocessing requires the upstream DWPose/WanPose ONNX weights, plus the Wan2.1 T2V 1.3B base model and One-to-All 1.3B_2 safetensors checkpoint shards. The adapter does not download these files.
- The adapter explicitly rejects anything other than one reference image. The current upstream inference path does not combine multiple reference photos.
- The source video is converted into pose-skeleton control frames. The upstream model is not given the original held objects as a separate conditioning input. Therefore, preservation of a guitar, book, phone, or other object in the person's hands is not supported or guaranteed.
- FP16 execution, T4 stability, output quality, identity consistency, background compositing, and object handling are not yet runtime-validated. `allow_gpu_launch` remains false; do not start Kaggle inference yet.
