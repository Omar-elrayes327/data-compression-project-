"""Quadtree image & video compression/decompression algorithms extracted from 52.ipynb."""

import numpy as np

from core.bitstream import read_bits, write_bits
from core.grayscale import as_uint8_2d

TILE = 64


# ============================================================
# Edge-Padding and Quadrant Decomposition Utilities
# ============================================================
def padded_size(height, width, tile=TILE):
    ph = ((height + tile - 1) // tile) * tile
    pw = ((width + tile - 1) // tile) * tile
    return ph, pw


def pad_image(img, tile=TILE):
    """Replicate edge pixels (bottom and right) so dimensions become multiples of tile."""
    img = np.asarray(img)
    if img.ndim != 2:
        raise ValueError("pad_image expects a 2-D (grayscale) array")
    h, w = img.shape
    ph, pw = padded_size(h, w, tile)
    if ph == h and pw == w:
        return img.copy()
    return np.pad(img, ((0, ph - h), (0, pw - w)), mode="edge")


def split_into_tiles(padded, tile=TILE):
    H, W = padded.shape
    if H % tile != 0 or W % tile != 0:
        raise ValueError("Image sides must be multiples of tile; call pad_image first")
    return [
        padded[r : r + tile, c : c + tile]
        for r in range(0, H, tile)
        for c in range(0, W, tile)
    ]


def assemble_tiles(tiles, rows, cols):
    return np.vstack(
        [np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)]
    )


def reconstruct_image(tiles, height, width, tile=TILE):
    ph, pw = padded_size(height, width, tile)
    rows, cols = ph // tile, pw // tile
    if len(tiles) != rows * cols:
        raise ValueError(f"Expected {rows * cols} tiles, got {len(tiles)}")
    full = assemble_tiles(tiles, rows, cols)
    return np.ascontiguousarray(full[:height, :width], dtype=np.uint8)


# ============================================================
# Signed Exp-Golomb (Order 0)
# ============================================================
def to_unsigned(q):
    """Map signed integer to a non-negative integer (0->0, -1->1, +1->2, -2->3, ...)."""
    if q >= 0:
        return q * 2
    return -q * 2 - 1


def to_signed(u):
    if u % 2 == 0:
        return u // 2
    return -(u + 1) // 2


def exp_golomb_encode(n, k=0):
    if k != 0:
        raise ValueError("Only Order 0 is supported")
    if n < 0:
        raise ValueError("exp_golomb_encode expects a non-negative integer")
    binary = bin(n + 1)[2:]
    return ("0" * (len(binary) - 1)) + binary


def exp_golomb_decode(bits, pos, k=0):
    if k != 0:
        raise ValueError("Only Order 0 is supported")
    zeros = 0
    while pos < len(bits) and bits[pos] == "0":
        zeros += 1
        pos += 1
    if pos >= len(bits):
        raise ValueError("Incomplete Exp-Golomb code")
    length = zeros + 1
    if pos + length > len(bits):
        raise ValueError("Incomplete Exp-Golomb code")
    value = int(bits[pos : pos + length], 2)
    return value - 1, pos + length


# ============================================================
# Quadtree for Images (8 bits per leaf, no flag bit for 1x1 leaf)
# ============================================================
def encode_block_parts(block, threshold, out):
    size = block.shape[0]
    if size == 1:
        # Single pixel: no flag bit written — value encoded directly in 8 bits
        out.append(format(int(block[0, 0]), "08b"))
        return

    if int(block.max()) - int(block.min()) <= threshold:
        val = int(np.floor(float(np.mean(block)) + 0.5))
        val = max(0, min(255, val))
        out.append("0")
        out.append(format(val, "08b"))
        return

    half = size // 2
    out.append("1")
    encode_block_parts(block[:half, :half], threshold, out)  # TL
    encode_block_parts(block[:half, half:], threshold, out)  # TR
    encode_block_parts(block[half:, :half], threshold, out)  # BL
    encode_block_parts(block[half:, half:], threshold, out)  # BR


def encode_block(block, threshold):
    """Encode a power-of-2 square block and return a '0'/'1' bitstream string."""
    block = np.asarray(block)
    h, w = block.shape
    if h != w or h <= 0 or (h & (h - 1)) != 0:
        raise ValueError("block must be a square with side a power of 2")
    out = []
    encode_block_parts(block, threshold, out)
    return "".join(out)


def decode_block(bits, pos, size):
    """Read a single square block of side length 'size' starting at 'pos'; returns (block, next_pos)."""
    if not isinstance(bits, str):
        bits = "".join(bits)

    if size == 1:
        # Single pixel: no flag bit
        val = int(bits[pos : pos + 8], 2)
        return np.array([[val]], dtype=np.uint8), pos + 8

    flag = bits[pos]
    pos += 1

    if flag == "0":
        val = int(bits[pos : pos + 8], 2)
        pos += 8
        return np.full((size, size), val, dtype=np.uint8), pos

    if flag == "1":
        half = size // 2
        tl, pos = decode_block(bits, pos, half)
        tr, pos = decode_block(bits, pos, half)
        bl, pos = decode_block(bits, pos, half)
        br, pos = decode_block(bits, pos, half)
        top = np.hstack((tl, tr))
        bottom = np.hstack((bl, br))
        return np.vstack((top, bottom)), pos

    raise ValueError(f"Invalid flag bit '{flag}' at pos {pos - 1}")


# ============================================================
# Quadtree for Video Residuals (Signed Exp-Golomb Order 0)
# ============================================================
def encode_residual_block_parts(block, threshold, out):
    """Appends residue block bits to out, returns exact reconstructed block (int16)
    to guarantee the encoder and decoder references match.
    """
    size = block.shape[0]
    if size == 1:
        val = int(block[0, 0])
        out.append(exp_golomb_encode(to_unsigned(val), 0))
        return np.array([[val]], dtype=np.int16)

    if int(block.max()) - int(block.min()) <= threshold:
        val = int(np.floor(float(np.mean(block)) + 0.5))
        out.append("0")
        out.append(exp_golomb_encode(to_unsigned(val), 0))
        return np.full((size, size), val, dtype=np.int16)

    half = size // 2
    out.append("1")
    tl = encode_residual_block_parts(block[:half, :half], threshold, out)
    tr = encode_residual_block_parts(block[:half, half:], threshold, out)
    bl = encode_residual_block_parts(block[half:, :half], threshold, out)
    br = encode_residual_block_parts(block[half:, half:], threshold, out)
    return np.vstack((np.hstack((tl, tr)), np.hstack((bl, br))))


def decode_residual_block(bits, pos, size):
    if not isinstance(bits, str):
        bits = "".join(bits)

    if size == 1:
        u, pos = exp_golomb_decode(bits, pos, 0)
        return np.array([[to_signed(u)]], dtype=np.int16), pos

    flag = bits[pos]
    pos += 1

    if flag == "0":
        u, pos = exp_golomb_decode(bits, pos, 0)
        return np.full((size, size), to_signed(u), dtype=np.int16), pos

    if flag == "1":
        half = size // 2
        tl, pos = decode_residual_block(bits, pos, half)
        tr, pos = decode_residual_block(bits, pos, half)
        bl, pos = decode_residual_block(bits, pos, half)
        br, pos = decode_residual_block(bits, pos, half)
        return np.vstack((np.hstack((tl, tr)), np.hstack((bl, br)))), pos

    raise ValueError(f"Invalid residual flag bit '{flag}' at pos {pos - 1}")


# ============================================================
# File Coding Pipelines for Images and Videos
# ============================================================
def encode_image(img, path, setting):
    """Compress a 2-D grayscale uint8 image and save it as bits in path."""
    img = as_uint8_2d(img)
    threshold = int(setting)
    if not (0 <= threshold <= 255):
        raise ValueError("setting (threshold) must be in 0..255")

    h, w = img.shape
    # Header (40 bits): Height (16) + Width (16) + Threshold (8)
    out = [format(h, "016b"), format(w, "016b"), format(threshold, "08b")]

    padded = pad_image(img, TILE)
    for tile in split_into_tiles(padded, TILE):
        encode_block_parts(tile, threshold, out)

    return write_bits("".join(out), path)


def decode_image(path):
    """Reconstruct a 2-D grayscale uint8 image solely from the file."""
    bits = read_bits(path)
    if len(bits) < 40:
        raise ValueError("File too short to contain image header")

    h = int(bits[0:16], 2)
    w = int(bits[16:32], 2)
    _threshold = int(bits[32:40], 2)
    pos = 40

    ph, pw = padded_size(h, w, TILE)
    num_tiles = (ph // TILE) * (pw // TILE)

    tiles = []
    for _ in range(num_tiles):
        tile, pos = decode_block(bits, pos, TILE)
        tiles.append(tile)

    return reconstruct_image(tiles, h, w, TILE)


def encode_video(frames, path, setting):
    """Compress a list of 2-D grayscale frames and save them to a file on path."""
    if not frames:
        raise ValueError("frames list must not be empty")
    threshold = int(setting)
    if not (0 <= threshold <= 255):
        raise ValueError("setting (threshold) must be in 0..255")

    clean_frames = [as_uint8_2d(f) for f in frames]
    h, w = clean_frames[0].shape
    for f in clean_frames[1:]:
        if f.shape != (h, w):
            raise ValueError("All video frames must share the same shape")

    num_frames = len(clean_frames)
    # Header (56 bits): Frame count (16) + Height (16) + Width (16) + Threshold (8)
    out = [
        format(num_frames, "016b"),
        format(h, "016b"),
        format(w, "016b"),
        format(threshold, "08b"),
    ]

    ph, pw = padded_size(h, w, TILE)
    rows, cols = ph // TILE, pw // TILE

    # First frame (I-frame): encoded as an image
    first_padded = pad_image(clean_frames[0], TILE)
    first_tiles_bits = []
    for tile in split_into_tiles(first_padded, TILE):
        encode_block_parts(tile, threshold, first_tiles_bits)
    first_bits = "".join(first_tiles_bits)
    out.append(first_bits)

    # Reconstruct the first frame on transmitter side to serve as identical reference frame
    pos = 0
    rec_tiles = []
    for _ in range(rows * cols):
        t, pos = decode_block(first_bits, pos, TILE)
        rec_tiles.append(t)
    prev_rec = assemble_tiles(rec_tiles, rows, cols)

    # Subsequent frames (P-frames): encode tree of residuals against reconstructed reference frame
    for frame in clean_frames[1:]:
        cur_padded = pad_image(frame, TILE)
        diff = cur_padded.astype(np.int16) - prev_rec.astype(np.int16)
        diff_rec_tiles = []
        for tile in split_into_tiles(diff, TILE):
            diff_rec_tiles.append(
                encode_residual_block_parts(tile, threshold, out)
            )
        diff_rec = assemble_tiles(diff_rec_tiles, rows, cols)
        prev_rec = np.clip(prev_rec.astype(np.int16) + diff_rec, 0, 255).astype(
            np.uint8
        )

    return write_bits("".join(out), path)


def decode_video(path):
    """Reconstruct video frame sequence 2-D uint8 arrays solely from the file."""
    bits = read_bits(path)
    if len(bits) < 56:
        raise ValueError("File too short to contain video header")

    num_frames = int(bits[0:16], 2)
    h = int(bits[16:32], 2)
    w = int(bits[32:48], 2)
    _threshold = int(bits[48:56], 2)
    pos = 56

    ph, pw = padded_size(h, w, TILE)
    rows, cols = ph // TILE, pw // TILE
    num_tiles = rows * cols

    # Decode first frame
    first_tiles = []
    for _ in range(num_tiles):
        tile, pos = decode_block(bits, pos, TILE)
        first_tiles.append(tile)
    prev_rec = assemble_tiles(first_tiles, rows, cols)
    frames_out = [np.ascontiguousarray(prev_rec[:h, :w], dtype=np.uint8)]

    # Decode remaining residual P-frames
    for _ in range(num_frames - 1):
        diff_tiles = []
        for _ in range(num_tiles):
            dt, pos = decode_residual_block(bits, pos, TILE)
            diff_tiles.append(dt)
        diff_rec = assemble_tiles(diff_tiles, rows, cols)
        prev_rec = np.clip(prev_rec.astype(np.int16) + diff_rec, 0, 255).astype(
            np.uint8
        )
        frames_out.append(np.ascontiguousarray(prev_rec[:h, :w], dtype=np.uint8))

    return frames_out
