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


## Model inventory and Kaggle execution order

The complete research-backed stage registry is `config/model_pipeline.json`. It is a plan and safety contract; it does not mean every checkpoint has been downloaded or every adapter is production-ready.

### Selected order

1. **Florence-2-base (0.23B, candidate):** inspect sampled frames, caption the held object and provide phrase-grounding boxes. Load only for object discovery, then unload. It is not yet integrated.
2. **SAM 2.1 small (46M, candidate):** propagate separate person and held-object masks through the source video. The repository has a SAM2 tracking scaffold, but currently requires a starting point and has no automatic person/object selection UI. Checkpoint, T4 FP16 path and object-mask workflow are not yet validated. Unload after masks.
3. **One-to-All pose preprocessing:** use the upstream VitPose whole-body ONNX and YOLOv10m ONNX assets to prepare reference/motion inputs. The adapter calls the upstream preprocessing code; the ONNX files are not included or downloaded yet.
4. **One-to-All Animation 1.3B_2 + Wan2.1 T2V 1.3B:** primary full-body motion/identity candidate. The experimental FP16 adapter is present, but no Kaggle T4 execution has verified it. Current upstream adapter accepts exactly one reference photo and does not condition on the original held object.
5. **CPU compositing and FFmpeg:** preserve original audio and render only after frame/mask integrity checks. Basic person-mask compositing and final frame renderer exist; separate held-object restoration/layer ordering still needs implementation and tests.

### Optional alternative, not in the default full-body path

**DreamID-V-Wan-1.3B-Faster** is a face-swap model, not a whole-body replacement model. Its official instructions use a Wan2.1 1.3B base, a DreamID-V checkpoint, DWPose ONNX assets and a single-GPU inference command at 832×480. The Faster checkpoint is about 5.69 GB (the published repository bundle is about 12.9 GB). It is a useful face-only comparison candidate, but is not integrated and is not yet proven on Kaggle T4. Do not download it for the default full-body job.

### Present in this repository vs. still missing

- Code present: One-to-All experimental adapter; GPU stage manager; SAM2 tracking scaffold; basic video compositor; frame-sequence validation; FFmpeg render/audio-remux code; model preflight and model-stage registry.
- Not yet downloaded or runtime-tested: One-to-All base/checkpoint weights; One-to-All pose ONNX assets; SAM 2.1 small checkpoint; Florence-2 weights; DreamID-V weights.
- Not yet implemented: automatic person/object selection; separate object masks and hand/object occlusion ordering; multi-reference fusion; tested end-to-end Kaggle adapter; upload page connected to inference.
- No WAN 2.2 model is part of this selected plan. The selected full-body candidate uses Wan2.1 T2V 1.3B as its base.

### GPU memory lifecycle

Only one GPU-heavy model may be resident at a time: Florence-2 (if needed) → unload → SAM 2.1 (if needed) → unload → One-to-All generator → unload. Pose ONNX preprocessing and final rendering should run on CPU where practical. The optional DreamID-V branch is an alternative face-only job, not another model to keep resident alongside One-to-All.

Kaggle launch remains disabled until the T4 FP16 smoke test, separate object/person mask test, object restoration/compositing test, frame-count/audio handoff and complete workflow are validated.


## Object discovery, independent masks and object restoration (code added)

- `src/florence2_objects.py` runs Florence-2-base object detection on a selected frame and returns labeled bounding boxes. It does not silently decide which person is the target when several are present; the calling workflow must resolve ambiguous selections.
- `src/region_tracking.py` sends independent box prompts (one ID per person/object) to SAM2 video propagation and writes a separate mask sequence for each region. It fails if a region disappears on any frame; it does not copy a neighboring mask and pretend tracking succeeded.
- `src/video_composite.py` can now restore original object pixels from separate object masks above the generated person layer, while keeping the original background outside the person mask and remuxing original audio. Object masks must be checked carefully: if a mask includes the old hand, that hand will also be restored. Correct hand/object depth ordering is not automatically inferred.
- These are integrated code paths, not proof of production quality. Florence-2/SAM2 model downloads, Kaggle T4 tests, mask quality, and the full user upload workflow remain unverified. GPU launch remains disabled.

## First one-off Kaggle test (new)

A Kaggle notebook upload interface and runner have been added for the exact first test:
- Source clip: `1000239343.mp4` (13.12 s, 720×1280, 30 FPS, original audio).
- Reference sheet: `1000239797(1).png` (five full-body views).
- Notebook: `kaggle/MP_Mandi_First_Test.ipynb`.
- Runner: `kaggle/run_test.py`.

Open/import the notebook in Kaggle, set **GPU T4** and **Internet ON**, upload those two original files in the notebook widget, and press **RUN TEST**. The runner downloads the pinned One-to-All 1.3B_2/Wan2.1 base and SAM2.1 Small weights into the Kaggle session, processes masks first, unloads SAM2, runs One-to-All in FP16, composites the generated person inside the source person mask, restores a separately tracked small held-object region, and remuxes original audio. The final MP4 is written to `/kaggle/working/mp_mandi_result.mp4`.

This is a **first runtime experiment**, not a claim of a proven successful render. The SAM2 prompts are calibrated to this exact 720×1280 clip (person point and held-object box). The notebook intentionally fails if the clip dimensions differ or either mask sequence is incomplete. The first run may expose T4 precision, dependency, memory, mask, or model-quality issues; those logs will identify the exact failing stage. The notebook uses the front-facing first panel as the single One-to-All reference because the current upstream inference entrypoint does not fuse all five views. All five panels are extracted and retained, but only one is consumed by the model in this first test.


## GitHub-only Kaggle API control (current)

The user-facing control is GitHub Actions only. Do not open Kaggle or manually run a Kaggle notebook.
- Press **Run workflow** on `.github/workflows/kaggle-api-test.yml`.
- GitHub Actions publishes the two committed files in `test_inputs/` as a private Kaggle dataset using the existing `KAGGLE_USERNAME` and `KAGGLE_KEY` repository secrets.
- Actions pushes the API worker kernel, waits for Kaggle completion, and downloads the inference payload.
- Kaggle returns generated frames and person/object masks only.
- GitHub Actions performs the final CPU render/composite, restores original audio, and publishes `final_replacement.mp4` as the `mp-mandi-final-video` artifact.

Required exact repository input paths:
- `test_inputs/source_video.mp4`
- `test_inputs/reference_sheet.png`

The API workflow is implemented and the repository validation passes. The two binary inputs must exist at those exact paths before Run workflow can proceed. Conversation attachments are not automatically committed to GitHub. The existing Kaggle API secrets are consumed by the workflow; their values are never read or printed.
