"""Grayscale conversion and array normalization utilities extracted from 52.ipynb."""

import numpy as np


def as_uint8_2d(img):
    """Validate and normalize a 2-D grayscale array to uint8."""
    arr = np.asarray(img)
    if arr.ndim != 2:
        raise ValueError("Expected a 2-D (grayscale) array")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def bgr_to_grayscale(frame_bgr):
    """Convert a BGR (or already grayscale) frame to contiguous 2-D uint8 grayscale."""
    import cv2

    if frame_bgr is None:
        raise ValueError("Empty frame provided for grayscale conversion")
    if frame_bgr.ndim == 2:
        return np.ascontiguousarray(as_uint8_2d(frame_bgr), dtype=np.uint8)
    if frame_bgr.ndim == 3 and frame_bgr.shape[2] == 4:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGRA2GRAY)
    elif frame_bgr.ndim == 3 and frame_bgr.shape[2] == 3:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"Unsupported image channel shape: {frame_bgr.shape}")
    return np.ascontiguousarray(gray, dtype=np.uint8)
