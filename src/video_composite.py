from pathlib import Path
import subprocess
import cv2
import numpy as np


def composite_video(
    original_video, generated_video, mask_dir, output_video,
    original_audio_video=None, feather=7, grow=4, object_mask_dirs=None,
):
    """Replace only the selected person and restore separately tracked source objects.

    Object masks are composited last so source object pixels sit above the generated
    person. This preserves object appearance but does not infer hand/object depth;
    masks must exclude the old hand unless restoring the hand is intentional.
    """
    masks = Path(mask_dir)
    object_mask_dirs = {str(name): Path(path) for name, path in (object_mask_dirs or {}).items()}
    src = cv2.VideoCapture(str(original_video))
    gen = cv2.VideoCapture(str(generated_video))
    if not src.isOpened() or not gen.isOpened():
        raise RuntimeError("Cannot open source or generated video.")
    fps = src.get(cv2.CAP_PROP_FPS) or 16.0
    w = int(src.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(src.get(cv2.CAP_PROP_FRAME_HEIGHT))
    expected_src = int(src.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    expected_gen = int(gen.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if expected_src and expected_gen and expected_src != expected_gen:
        src.release(); gen.release()
        raise RuntimeError(f"Source/generated frame count mismatch: {expected_src} != {expected_gen}")

    output_path = Path(output_video)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    silent = str(output_path.with_name(output_path.stem + "_silent.mp4"))
    writer = cv2.VideoWriter(silent, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        src.release(); gen.release()
        raise RuntimeError("Could not create intermediate video writer.")

    idx = 0
    try:
        while True:
            ok_a, original = src.read()
            if not ok_a:
                break
            ok_b, generated = gen.read()
            if not ok_b:
                raise RuntimeError(f"Generated video ended early at frame {idx}.")
            generated = cv2.resize(generated, (w, h), interpolation=cv2.INTER_LINEAR)
            person_path = masks / f"{idx:05d}.png"
            if not person_path.is_file():
                raise RuntimeError(f"Missing person mask frame {idx}.")
            person_mask = cv2.imread(str(person_path), cv2.IMREAD_GRAYSCALE)
            if person_mask is None:
                raise RuntimeError(f"Unreadable person mask frame {idx}.")
            person_mask = cv2.resize(person_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            if grow:
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow * 2 + 1, grow * 2 + 1))
                person_mask = cv2.dilate(person_mask, kernel, iterations=1)
            if feather:
                person_mask = cv2.GaussianBlur(person_mask, (feather * 2 + 1, feather * 2 + 1), 0)
            alpha = (person_mask.astype(np.float32) / 255.0)[..., None]
            frame = (generated.astype(np.float32) * alpha + original.astype(np.float32) * (1-alpha))

            # Restore each tracked object from the source as a separate foreground layer.
            for object_name, object_dir in object_mask_dirs.items():
                object_path = object_dir / f"{idx:05d}.png"
                if not object_path.is_file():
                    raise RuntimeError(f"Missing {object_name} object mask frame {idx}.")
                object_mask = cv2.imread(str(object_path), cv2.IMREAD_GRAYSCALE)
                if object_mask is None:
                    raise RuntimeError(f"Unreadable {object_name} object mask frame {idx}.")
                object_mask = cv2.resize(object_mask, (w, h), interpolation=cv2.INTER_NEAREST)
                object_alpha = (object_mask.astype(np.float32) / 255.0)[..., None]
                frame = original.astype(np.float32) * object_alpha + frame * (1-object_alpha)

            writer.write(frame.clip(0, 255).astype(np.uint8))
            idx += 1
        extra_generated = gen.read()[0]
        if extra_generated:
            raise RuntimeError("Generated video contains extra frames after source ended.")
        if expected_src and idx != expected_src:
            raise RuntimeError(f"Composited {idx} frames, expected {expected_src}.")
    finally:
        src.release()
        gen.release()
        writer.release()

    audio_src = original_audio_video or original_video
    cmd = [
        "ffmpeg", "-y", "-i", silent, "-i", str(audio_src),
        "-map", "0:v:0", "-map", "1:a?", "-c:v", "libx264",
        "-preset", "veryfast", "-crf", "18", "-c:a", "aac",
        "-shortest", "-movflags", "+faststart", str(output_path),
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except Exception:
        Path(silent).unlink(missing_ok=True)
        raise
    Path(silent).unlink(missing_ok=True)
    return str(output_path)
