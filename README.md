# MP Mandi — full-body person replacement

## Current model decision

**Selected evaluation candidate: Tencent MimicMotion 1.1, using 16-frame U-Net tiles and a CPU VAE decode path.** This is a candidate selection only; it is not production-ready and Kaggle GPU launch remains disabled.

Official sources:
- Code: https://github.com/Tencent/MimicMotion
- Model weights: https://huggingface.co/tencent/MimicMotion
- SVD base: https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt-1-1

MimicMotion is not WAN-based. It requires the Stable Video Diffusion XT 1.1 base model, MimicMotion checkpoint and two DWPose ONNX models. The SVD XT 1.1 Hugging Face repository is gated: an account must accept the Stability AI license and authenticated access is required. The current GitHub-to-Kaggle workflow has no verified secure token-delivery path, so model download remains blocked. The official README states that the 16-frame U-Net can require at least 8 GB VRAM, while VAE decoding can require 16 GB; CPU VAE decoding is suggested for limited memory. The official sample uses 72-frame sequences and 6-frame tile overlap. No Kaggle T4 execution has verified the 16-frame + CPU-VAE configuration.

## Important limitations

- Official inference consumes one reference image. The supplied five-view contact sheet must be split and one view selected; upstream inference does not fuse all five views.
- MimicMotion uses the original video as a pose/motion guide and generates a new person video. It does not itself preserve the source background or arbitrary objects held in the source person's hands.
- The project's requested 8-frame/2-overlap batching is not the official 16-frame/6-overlap tiling. Compatibility and frame mapping must be implemented and tested before launch.
- CPU VAE decoding, T4 peak memory, disk footprint, temporal stability, face/hand quality and output frame alignment are unverified.
- SAM2 masks and CPU compositing may restore original background/object pixels, but do not automatically solve hand-object depth ordering or natural interaction.

## Safety gates

config/replacement_model.json and config/model_pipeline.json are the source of truth. src/model_preflight.py performs no downloads or GPU allocations and blocks launch until the MimicMotion adapter, CPU VAE route, frame mapping, project batching and T4 validation are explicitly verified. Keep allow_gpu_launch=false until all gates pass.

No WAN 2.1 or WAN 2.2 model is part of the selected path. One-to-All is retired from the default pipeline. Do not launch the Kaggle workflow while the adapter is marked unimplemented.

## Existing reusable code

- src/gpu_batch_manager.py: sequential stage/checkpoint manager and 8-frame/2-overlap helper; not yet connected to MimicMotion.
- src/reference_views.py: splits the five-view reference sheet and selects a single panel.
- src/sam2_tracking.py and src/region_tracking.py: mask-tracking scaffolds; not yet integrated with MimicMotion output.
- src/video_composite.py: background/object compositing helper; visual quality and hand/object ordering need validation.
- src/render_video.py and src/finalize_kaggle_result.py: GitHub CPU render and original-audio remux path.
- .github/workflows/kaggle-api-test.yml: GitHub Actions to Kaggle API orchestration. Do not run until the model adapter and input binaries are ready.

## Current status

- Model candidate selected: MimicMotion 1.1 (16-frame tile configuration).
- WAN 2.1/2.2 and One-to-All: not selected; must not be downloaded or invoked.
- MimicMotion adapter: not implemented.
- Kaggle T4 smoke test: not run.
- Original video/reference binaries in GitHub test_inputs/: not verified present.
- GPU launch: disabled.
