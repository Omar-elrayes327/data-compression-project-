"""Unit and integration tests verifying exact parity with 52.ipynb."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

WEB_DIR = Path(__file__).resolve().parent.parent
if str(WEB_DIR) not in sys.path:
    sys.path.insert(0, str(WEB_DIR))

from core.bitstream import read_bits, write_bits
from core.grayscale import as_uint8_2d
from core.metrics import compute_cr, compute_rmse, compute_video_rmse
from core.quadtree import (
    decode_block,
    decode_image,
    decode_video,
    encode_block,
    encode_image,
    encode_video,
    exp_golomb_decode,
    exp_golomb_encode,
    to_signed,
    to_unsigned,
)
from core.uniform import SUPPORTED_K_VALUES, uniform_coded_bits, uniform_quantize
from utils.validation import validate_k, validate_threshold, validate_upload


class _DummyUpload:
    def __init__(self, name, size):
        self.name = name
        self.size = size


class TestQuadtreeAndUniform(unittest.TestCase):
    def test_official_4x4_example(self):
        test_matrix = np.array(
            [
                [50, 50, 52, 51],
                [50, 51, 200, 10],
                [90, 90, 92, 91],
                [91, 90, 90, 92],
            ],
            dtype=np.uint8,
        )
        expected = "1000110010100110100001100111100100000001010001011010001011011"
        got = encode_block(test_matrix, 5)
        self.assertEqual(got, expected)
        self.assertEqual(len(got), 61)
        dec_block, next_pos = decode_block(got, 0, 4)
        self.assertEqual(next_pos, 61)
        self.assertEqual(dec_block.shape, (4, 4))

    def test_bitstream_roundtrip(self):
        bits = "1011001"
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "bits.bin")
            on_disk = write_bits(bits, path)
            self.assertEqual(on_disk, 8)
            self.assertTrue(read_bits(path).startswith(bits))

    def test_image_lossless_and_lossy(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "img.bin")
            for h, w in [(1, 1), (64, 64), (65, 64), (100, 37)]:
                img = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
                encode_image(img, path, 0)
                rec = decode_image(path)
                self.assertEqual(rec.shape, (h, w))
                self.assertEqual(rec.dtype, np.uint8)
                self.assertTrue(np.array_equal(rec, img))
                self.assertEqual(compute_rmse(img, rec), 0.0)

            img = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
            coded_bits = encode_image(img, path, 20)
            rec20 = decode_image(path)
            self.assertGreater(compute_cr(img.size * 8, coded_bits), 0.0)
            self.assertGreaterEqual(compute_rmse(img, rec20), 0.0)

    def test_video_lossless_and_lossy(self):
        rng = np.random.default_rng(1)
        base = rng.integers(20, 220, size=(64, 64), dtype=np.uint8)
        frames = [
            np.clip(base.astype(np.int16) + i * 3, 0, 255).astype(np.uint8)
            for i in range(4)
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "vid.bin")
            encode_video(frames, path, 0)
            rec0 = decode_video(path)
            self.assertEqual(len(rec0), 4)
            for r, o in zip(rec0, frames):
                self.assertTrue(np.array_equal(r, o))
            self.assertEqual(compute_video_rmse(frames, rec0), 0.0)

            encode_video(frames, path, 16)
            rec16 = decode_video(path)
            self.assertEqual(len(rec16), 4)
            self.assertGreaterEqual(compute_video_rmse(frames, rec16), 0.0)

    def test_exp_golomb_roundtrip(self):
        for d in [0, 1, -1, 2, -2, 10, -10, 100, -100, -255, 255]:
            u = to_unsigned(d)
            enc = exp_golomb_encode(u, 0)
            dec_u, end = exp_golomb_decode(enc, 0, 0)
            self.assertEqual(to_signed(dec_u), d)
            self.assertEqual(end, len(enc))

    def test_uniform_quantizer(self):
        img = np.arange(64, dtype=np.uint8).reshape(8, 8)
        for k in SUPPORTED_K_VALUES:
            rec = uniform_quantize(img, k)
            self.assertEqual(rec.shape, img.shape)
            self.assertEqual(rec.dtype, np.uint8)
            self.assertEqual(uniform_coded_bits(img.size, k), 64 * k)
        with self.assertRaises(ValueError):
            uniform_quantize(img, 8)

    def test_grayscale_as_uint8_2d(self):
        arr = np.array([[0, 300], [-5, 128]], dtype=np.int16)
        out = as_uint8_2d(arr)
        self.assertEqual(out.dtype, np.uint8)
        self.assertTrue(np.array_equal(out, np.array([[0, 255], [0, 128]], dtype=np.uint8)))

    def test_validation_helpers(self):
        self.assertEqual(validate_threshold("0"), 0)
        self.assertEqual(validate_threshold("255"), 255)
        for bad in ["", "  ", "-1", "256", "12.5", "abc", None]:
            with self.assertRaises(ValueError):
                validate_threshold(bad)

        for k in range(1, 8):
            self.assertEqual(validate_k(k), k)
        with self.assertRaises(ValueError):
            validate_k(0)

        self.assertEqual(validate_upload(_DummyUpload("photo.png", 1024)), ("image", ".png"))
        self.assertEqual(validate_upload(_DummyUpload("clip.mp4", 2048)), ("video", ".mp4"))
        with self.assertRaises(ValueError):
            validate_upload(_DummyUpload("empty.png", 0))
        with self.assertRaises(ValueError):
            validate_upload(_DummyUpload("doc.pdf", 1024))


if __name__ == "__main__":
    unittest.main()
