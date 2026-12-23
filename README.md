# WAN 2.2 — Single Person Full-Body Replacement (Kaggle)

Kaggle-first experimental prototype. It normalizes a short source video, tracks one clicked person with SAM 2.1, runs Wan 2.2 Animate 14B GGUF through ComfyUI with a replacement reference image, composites generated pixels inside the tracked mask, and restores the original audio.

The ComfyUI workflow is adapted from https://github.com/kelvinweijun/wan-2.2-animate-comfyui-kaggle.

## Important limitations
This is a prototype, not perfect VFX. The upstream Wan workflow does not itself isolate one person. This project adds SAM2 tracking and masked compositing. SAM2 can lose the target during heavy occlusion, crossings, motion blur and hand contact. A single mask can leave halos or clip a replacement whose silhouette differs substantially. The current run is limited to about 7 seconds, 480p and 16 fps. Long-video chunking and manual mask correction are not implemented. T4×2 detection does not mean the cards become one 32 GB GPU. Run a 3–5 second test first.

## Kaggle setup
1. Import kaggle/wan22_person_replace.ipynb into Kaggle.
2. Enable Internet and GPU; choose T4×2 if offered.
3. Run cells in order. Downloads are large.
4. Open the Gradio URL shown at the end.
5. Upload the source video and replacement reference image.
6. Enter X/Y coordinates of a point inside the target person in the first frame.
7. Preview the green mask. Generate only if the mask is correct.

## Secrets and APIs
- Running inside Kaggle: no Kaggle API key is needed.
- Optional Kaggle Secret HF_TOKEN: only for Hugging Face download access/rate limits. Public files should not require it.
- No Gemini, OpenAI, Exa, Supabase or database credentials are used.
- No GitHub Actions job launches GPU inference in this version.

## Files
- kaggle/wan22_person_replace.ipynb — Kaggle entry point.
- src/app.py — Gradio interface and orchestration.
- src/comfyui_client.py — ComfyUI API client.
- src/sam2_tracking.py — SAM 2.1 video mask tracking.
- src/video_composite.py — mask compositing and original audio restoration.
- workflows/wan22_animate_api.json — Wan 2.2 Animate API workflow.

Model weights and custom nodes retain their upstream licenses. Check each license before commercial use.
