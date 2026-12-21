"""Quadtree block-boundary visualization extracted from 52.ipynb."""

import cv2

from core.quadtree import TILE, pad_image, padded_size


def draw_quadtree_boundaries(img, threshold, tile_size=TILE):
    """Draw Quadtree block outlines on a grayscale image (returns RGB uint8 array)."""
    h, w = img.shape
    ph, pw = padded_size(h, w, tile_size)
    padded = pad_image(img, tile_size)
    canvas = cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)

    def trace(block, r, c, size):
        if size == 1:
            return
        if int(block.max()) - int(block.min()) <= threshold:
            cv2.rectangle(canvas, (c, r), (c + size, r + size), (0, 0, 255), 1)
            return
        half = size // 2
        trace(block[:half, :half], r, c, half)
        trace(block[:half, half:], r, c + half, half)
        trace(block[half:, :half], r + half, c, half)
        trace(block[half:, half:], r + half, c + half, half)

    for ri in range(0, ph, tile_size):
        for ci in range(0, pw, tile_size):
            tile = padded[ri : ri + tile_size, ci : ci + tile_size]
            trace(tile, ri, ci, tile_size)

    # Convert BGR -> RGB for Streamlit display
    return cv2.cvtColor(canvas[:h, :w], cv2.COLOR_BGR2RGB)
