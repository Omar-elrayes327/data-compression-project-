"""Media decoding and temporary-file-safe video encoding for the web app."""

import os
import tempfile
import cv2
import numpy as np

from core.grayscale import bgr_to_grayscale

MAX_VIDEO_FRAMES = 225  # 15 seconds at 15 fps
MAX_VIDEO_DURATION_SEC = 15.0


def decode_uploaded_image(file_bytes):
    """Decode uploaded image bytes into (bgr_preview, grayscale_2d_uint8)."""
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if bgr is None:
        raise ValueError("Could not decode the uploaded image. The file may be corrupted or unsupported.")
    gray = bgr_to_grayscale(bgr)
    if bgr.ndim == 2:
        preview_rgb = cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)
    elif bgr.shape[2] == 4:
        preview_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGRA2RGB)
    else:
        preview_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return preview_rgb, gray


def decode_uploaded_video(file_bytes, suffix=".mp4"):
    """Decode uploaded video bytes into (gray_frames, fps, was_truncated, truncation_reason).
    Preserves original dimensions and frame rate, capped at MAX_VIDEO_FRAMES / MAX_VIDEO_DURATION_SEC.
    """
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise ValueError("Could not open the uploaded video. The file may be corrupted or unsupported.")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0 or np.isnan(fps):
            fps = 15.0

        frames = []
        was_truncated = False
        truncation_reason = ""
        max_frames_by_duration = int(round(fps * MAX_VIDEO_DURATION_SEC))
        frame_limit = min(MAX_VIDEO_FRAMES, max(1, max_frames_by_duration))

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(bgr_to_grayscale(frame))
            if len(frames) >= frame_limit:
                # Check if there is at least one more frame
                more, _ = cap.read()
                if more:
                    was_truncated = True
                    truncation_reason = (
                        f"Video exceeded the {frame_limit}-frame / {MAX_VIDEO_DURATION_SEC:.0f}s "
                        f"processing limit; processed the first {frame_limit} frames."
                    )
                break

        cap.release()
        if not frames:
            raise ValueError("The uploaded video contains no readable frames.")
        return frames, float(fps), was_truncated, truncation_reason
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def frames_to_mp4_bytes(frames, fps=15.0):
    """Encode a list of 2-D uint8 grayscale frames into MP4 bytes for Streamlit playback."""
    if not frames:
        raise ValueError("Cannot build video from empty frame list.")
    h, w = frames[0].shape
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp_path = tmp.name

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(tmp_path, fourcc, float(fps), (w, h), isColor=False)
        if not writer.isOpened():
            raise RuntimeError("Failed to initialize video writer.")
        for f in frames:
            writer.write(f)
        writer.release()

        with open(tmp_path, "rb") as f:
            return f.read()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
