"""Compression Ratio (CR) and Root Mean Square Error (RMSE) metrics from 52.ipynb."""

import numpy as np


def compute_rmse(orig, rec):
    """Compute Root Mean Square Error between original and reconstructed 2-D arrays."""
    diff = orig.astype(np.float64) - rec.astype(np.float64)
    return float(np.sqrt(np.mean(diff * diff)))


def compute_video_rmse(orig_frames, rec_frames):
    """Compute overall RMSE across all frames (matching 52.ipynb aggregation)."""
    if not orig_frames or len(orig_frames) != len(rec_frames):
        raise ValueError("Original and reconstructed frame lists must be non-empty and equal length")
    return float(np.sqrt(np.mean([compute_rmse(o, r) ** 2 for o, r in zip(orig_frames, rec_frames)])))


def compute_cr(original_bits, coded_bits):
    """Compute Compression Ratio: CR = original_bits / coded_bits."""
    if coded_bits <= 0:
        return 1.0
    return float(original_bits) / float(coded_bits)
