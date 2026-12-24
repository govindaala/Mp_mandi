# MP Mandi — full-body person replacement

## Selected technical candidate

**Tencent MimicMotion 1.1 + Stable Video Diffusion XT 1.1**, pinned to upstream commit
`6907bdcc259a6a048d41a365e840d22274f9256c`.

- Upstream code: https://github.com/Tencent/MimicMotion
- MimicMotion checkpoint: https://huggingface.co/tencent/MimicMotion
- Base model: https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt-1-1
- Kaggle adapter: `kaggle/mimicmotion_adapter.py`

The adapter checks out the pinned upstream source, applies a CPU FP32 VAE decode patch, forces DWPose to CPU, downloads the model dependencies only after the launch gate, and runs the official `inference.py` entrypoint. This path is implemented in code but has not yet been tested on Kaggle T4.

## Actual model contract and remaining integration

- MimicMotion consumes one reference image. The supplied five-view contact sheet must be split and one real panel selected; no generated substitute reference is used.
- The current adapter uses upstream 16-frame tiles with 6-frame overlap. The requested project-level 8-frame/2-overlap batching is **not yet integrated**. Do not claim that changing the model tile parameters to 8/2 is compatible without testing.
- MimicMotion generates the replacement person from source-video pose guidance. It does not preserve the arbitrary original background or held objects by itself.
- Source-person masks, separately tracked held-object masks, hand/object occlusion order and final compositing still require integration and visual QA.
- Original audio is restored later by the GitHub CPU finalization path.
- Kaggle T4 VRAM, CPU VAE decoding speed, full source-frame mapping and final visual quality remain unverified.

## Safety gates and execution policy

`config/replacement_model.json` and `config/model_pipeline.json` are the source of truth. Kaggle inference remains disabled until the selected adapter and the complete mask/composite path are verified, model access is configured, frame alignment is exact, and the original-audio finalizer passes.

No WAN 2.1 or WAN 2.2 model is part of the selected path. One-to-All is retired from the default pipeline.

## Existing reusable code

- `kaggle/mimicmotion_adapter.py`: pinned MimicMotion checkout, CPU FP32 VAE patch, CPU DWPose, inference config and generated-frame extraction.
- `src/mimicmotion_runtime_patch.py`: CPU VAE decode helper and upstream tile-index preflight utilities.
- `src/gpu_batch_manager.py`: sequential stage/checkpoint manager and 8-frame/2-overlap helper; not connected to the current MimicMotion adapter.
- `src/reference_views.py`: splits the five-view contact sheet and selects one real panel.
- `src/florence2_objects.py`, `src/region_tracking.py`, `src/sam2_tracking.py`: object proposal and tracking scaffolds; not yet integrated into the MimicMotion runner.
- `src/video_composite.py`: background/object compositing helper; hand/object ordering still needs visual validation.
- `src/render_video.py` and `src/finalize_kaggle_result.py`: GitHub CPU render and original-audio remux path.
- `.github/workflows/mimicmotion-t4-smoke.yml`: separate short model-only T4 smoke test; it does not create a final replacement video.
- `.github/workflows/kaggle-api-test.yml`: full pipeline workflow; launch gate remains closed.

## Current verified status

- Selected candidate and upstream commit: pinned in repository configuration.
- Adapter and CPU VAE patch: code present; Kaggle runtime not verified.
- GitHub CPU unit validation: previous run `51501185539` passed; latest configuration update is being validated.
- Kaggle T4 smoke test: not run.
- Original background, person/object masks and hand-object compositing: not integrated/verified.
- Original source video and reference image are **not present** at `test_inputs/source_video.mp4` and `test_inputs/reference_sheet.png` in GitHub.
- The smoke test also requires a GitHub Environment secret named `HF_TOKEN`; the previous environment audit showed only `KAGGLE_API` and `KAGGLE_USERNAME`, not HF_TOKEN. The workflow passes the token through the private Kaggle input dataset and never prints it.
- The smoke test cannot start until the exact supplied video/reference files are present in `test_inputs/` and HF_TOKEN is configured.
- GPU launch: disabled.
