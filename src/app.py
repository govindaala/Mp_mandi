import os, sys, tempfile, subprocess
from pathlib import Path
import cv2, gradio as gr
from sam2_tracking import extract_frames, track_selected_person
from video_composite import composite_video
from comfyui_client import ComfyUIClient

ROOT=Path("/kaggle/working/Mp_mandi")
WORKFLOW=ROOT/"workflows/wan22_animate_api.json"
SAM_CKPT="/kaggle/working/sam2.1_hiera_base_plus.pt"
SAM_CONFIG="configs/sam2.1/sam2.1_hiera_b+.yaml"
COMFY=ComfyUIClient()
os.chdir("/kaggle/working/sam2")

def normalize_video(source, target, seconds=7):
    cmd=["ffmpeg","-y","-i",str(source),"-t",str(seconds),"-vf","scale='min(480,iw)':-2:force_original_aspect_ratio=decrease,fps=16","-an","-c:v","libx264","-preset","veryfast","-crf","20","-pix_fmt","yuv420p",str(target)]
    subprocess.run(cmd,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE); return str(target)

def show_first_frame(video):
    if video is None: return None
    work=Path(tempfile.mkdtemp(prefix="wan_frame_"))
    normalized=normalize_video(video,work/"normalized.mp4")
    cap=cv2.VideoCapture(normalized); ok,frame=cap.read(); cap.release()
    if not ok: return None
    return cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)

def select_point(image, evt: gr.SelectData):
    if evt.index is None: return 0,0
    px,py=evt.index
    return int(px),int(py)

def preview_mask(video,x,y):
    if video is None: raise gr.Error("Upload a video first.")
    work=Path(tempfile.mkdtemp(prefix="wan_preview_")); normalized=normalize_video(video,work/"normalized.mp4")
    frames=work/"frames"; masks=work/"masks"; extract_frames(normalized,frames)
    track_selected_person(frames,masks,int(x),int(y),SAM_CKPT,SAM_CONFIG)
    first=cv2.imread(str(frames/"00000.jpg")); mask=cv2.imread(str(masks/"00000.png"),0)
    tint=first.copy(); tint[mask>0]=(40,220,40)
    overlay=cv2.addWeighted(first,.55,tint,.45,0)
    return cv2.cvtColor(overlay,cv2.COLOR_BGR2RGB)

def generate(video,reference,x,y,prompt,negative):
    if video is None or reference is None: raise gr.Error("Upload both video and reference image.")
    work=Path(tempfile.mkdtemp(prefix="wan_replace_")); normalized=normalize_video(video,work/"normalized.mp4")
    frames=work/"frames"; masks=work/"masks"; extract_frames(normalized,frames)
    track_selected_person(frames,masks,int(x),int(y),SAM_CKPT,SAM_CONFIG)
    generated=COMFY.run(WORKFLOW,normalized,reference,prompt,negative)
    final=work/"final_replacement.mp4"
    composite_video(normalized,generated,masks,final,original_audio_video=video)
    return str(final)

with gr.Blocks(title="WAN 2.2 Single Person Replacement") as demo:
    gr.Markdown("# WAN 2.2 — Single Person Full-Body Replacement\nUpload a source video and a replacement character reference. Select the target with a point inside the person on the first frame.")
    with gr.Row():
        video=gr.Video(label="Original video")
        reference=gr.Image(label="Replacement reference image",type="filepath")
    first_frame=gr.Image(label="Click the person to select (coordinates fill automatically)")
    video.change(show_first_frame,video,first_frame)
    with gr.Row():
        x=gr.Number(label="Target X (pixels)",value=240,precision=0)
        y=gr.Number(label="Target Y (pixels)",value=240,precision=0)
    first_frame.select(select_point,first_frame,[x,y])
    prompt=gr.Textbox(label="Prompt",value="Replace the selected person with the reference character. Preserve the source video's pose, body movement and timing.")
    negative=gr.Textbox(label="Negative prompt",value="blurry, distorted anatomy, extra limbs, flicker, text, watermark")
    preview=gr.Button("Preview selected-person mask")
    mask_view=gr.Image(label="Green = selected-person mask")
    preview.click(preview_mask,[video,x,y],mask_view)
    run=gr.Button("Generate replacement",variant="primary")
    output=gr.Video(label="Final video with original audio")
    run.click(generate,[video,reference,x,y,prompt,negative],output)
    gr.Markdown("Prototype limit: 7 seconds, 480p, 16 fps. Check the mask preview first. Heavy occlusion and hand contacts may need manual correction.")
demo.queue(max_size=1).launch(server_name="0.0.0.0",server_port=7860,share=True)
