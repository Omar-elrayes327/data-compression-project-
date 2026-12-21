"""Uniform Scalar Quantizer baseline extracted from 52.ipynb."""

import numpy as np

SUPPORTED_K_VALUES = [1, 2, 3, 4, 5, 6, 7]


def uniform_quantize(img, k):
    """Baseline Quantizer: step size = 256 / 2^k for k in 1..7."""
    if k not in SUPPORTED_K_VALUES:
        raise ValueError(f"k must be an integer in {SUPPORTED_K_VALUES}, got {k}")
    step = 256 / (2**k)
    q = np.floor(img.astype(np.float64) / step)
    return np.clip(np.floor((q + 0.5) * step), 0, 255).astype(np.uint8)


def uniform_coded_bits(num_pixels, k):
    """Return total coded bits for uniform quantization at k bits per pixel."""
    return int(num_pixels) * int(k)
