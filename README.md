# MP Mandi — full-body person replacement

## Current model decision

**Current research candidate: MagicAnimate + Stable Diffusion 1.5 + DensePose.** This is not yet selected for production and Kaggle GPU launch remains disabled.

Official sources:
- Code: https://github.com/magic-research/magic-animate
- MagicAnimate weights: https://huggingface.co/zcxu-eric/MagicAnimate
- Stable Diffusion 1.5 base: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5

The official MagicAnimate repository describes a pipeline built from Stable Diffusion 1.5, an MSE-finetuned VAE, an appearance encoder, DensePose ControlNet and temporal attention. The Hugging Face MagicAnimate checkpoint page declares BSD-3-Clause; the SD 1.5 base uses CreativeML OpenRAIL-M. The complete set's Kaggle T4 memory use and the full replacement workflow have not been tested.

## Important candidate limitations

- MagicAnimate animates a reference human image from pose guidance; it does not natively replace a person inside an existing video while preserving arbitrary original background and objects held in their hands.
- The upstream inference path uses one reference image; the supplied five-view sheet must be split and a single suitable panel selected.
- No T4 VRAM benchmark, pinned adapter, frame mapping, person/object mask integration or final composite has been verified.
- Keep 8-frame/2-overlap as the requested downstream processing policy, but do not force it into the model's internal temporal windows until tested.
- Source-person and held-object masks must be separate; hand/object depth ordering requires visual QA.

## Rejected model: Tencent MimicMotion

Do not use Tencent MimicMotion weights in the production publishing pipeline. Its model license restricts use to academic, research and education purposes and expressly disallows commercial or production use. The adapter remains only as an unexecuted technical research artifact. License: https://huggingface.co/tencent/MimicMotion/blob/main/LICENSE

## Safety gates

config/replacement_model.json and config/model_pipeline.json are the source of truth. src/model_preflight.py blocks Kaggle inference until the candidate model adapter, memory test, frame mapping, source-person and held-object masks, background composite, original audio remux, model access and license review are explicitly verified.

No WAN 2.1 or WAN 2.2 model is part of the current research path. One-to-All is retired from the default pipeline. Do not launch the Kaggle workflow while any gate remains unverified.

## Existing reusable code

- src/gpu_batch_manager.py: sequential stage/checkpoint manager and 8-frame/2-overlap helper; not connected to a production inference adapter.
- src/reference_views.py: splits the supplied five-view contact sheet and selects one real panel.
- src/florence2_objects.py: object proposals; ambiguous person/object selection must be resolved explicitly.
- src/region_tracking.py and src/sam2_tracking.py: SAM2 mask tracking scaffolds; not yet integrated with the selected candidate.
- src/video_composite.py: background/object compositing helper; hand/object ordering needs visual validation.
- src/render_video.py and src/finalize_kaggle_result.py: GitHub CPU render and original-audio remux path.
- .github/workflows/kaggle-api-test.yml: GitHub Actions to Kaggle API orchestration. Its launch gate must remain closed until all checks pass.

## Current status

- Research candidate: MagicAnimate + SD 1.5 + DensePose.
- Tencent MimicMotion: rejected for production by its model license.
- MagicAnimate adapter: not implemented.
- Kaggle T4 smoke test: not run.
- Person/object masks and compositing: not production-verified.
- Original video/reference binaries in GitHub test_inputs/: not verified present.
- GPU launch: disabled.
