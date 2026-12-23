from pathlib import Path
import subprocess
import cv2
import numpy as np

def composite_video(original_video, generated_video, mask_dir, output_video, original_audio_video=None, feather=7, grow=4):
    masks = Path(mask_dir)
    src = cv2.VideoCapture(str(original_video)); gen = cv2.VideoCapture(str(generated_video))
    if not src.isOpened() or not gen.isOpened(): raise RuntimeError("Cannot open source or generated video.")
    fps = src.get(cv2.CAP_PROP_FPS) or 16.0
    w, h = int(src.get(cv2.CAP_PROP_FRAME_WIDTH)), int(src.get(cv2.CAP_PROP_FRAME_HEIGHT))
    silent = str(Path(output_video).with_name("composite_silent.mp4"))
    writer = cv2.VideoWriter(silent, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w,h))
    idx = 0
    while True:
        ok_a, a = src.read()
        if not ok_a: break
        ok_b, b = gen.read()
        if not ok_b: break
        b = cv2.resize(b, (w,h), interpolation=cv2.INTER_LINEAR)
        mp = masks / f"{idx:05d}.png"
        if not mp.exists(): raise RuntimeError(f"Missing mask frame {idx}.")
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        m = cv2.resize(m, (w,h), interpolation=cv2.INTER_NEAREST)
        if grow:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow*2+1,grow*2+1))
            m = cv2.dilate(m, kernel, iterations=1)
        if feather: m = cv2.GaussianBlur(m, (feather*2+1,feather*2+1), 0)
        alpha = (m.astype(np.float32)/255.0)[...,None]
        writer.write((b.astype(np.float32)*alpha + a.astype(np.float32)*(1-alpha)).clip(0,255).astype(np.uint8))
        idx += 1
    src.release(); gen.release(); writer.release()
    if idx == 0: raise RuntimeError("No frames composited.")
    audio_src = original_audio_video or original_video
    cmd = ["ffmpeg","-y","-i",silent,"-i",str(audio_src),"-map","0:v:0","-map","1:a?","-c:v","libx264","-preset","veryfast","-crf","18","-c:a","aac","-shortest","-movflags","+faststart",str(output_video)]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    Path(silent).unlink(missing_ok=True)
    return str(output_video)
