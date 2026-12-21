# Quadtree Image & Video Compression — Web Application

A minimal, single-page **Streamlit** web application that exposes the Quadtree and Uniform Scalar Quantizer compression algorithms from [52.ipynb](../52.ipynb) for interactive image and video compression.

---

## 1. Application Overview

Users can:
1. **Upload Media:** Upload an image or video, preview it, and convert it to 8-bit grayscale.
2. **Quadtree Compression:** Enter a quality `Threshold` (`0–255`), compress and decompress the media using the Quadtree algorithm, inspect the adaptive block-partition boundaries, and view **Compression Ratio (CR)** and **Root Mean Square Error (RMSE)**.
3. **Uniform Compression & Comparison:** Select a bit depth `K` (`1–7` bits per pixel) for the Uniform Scalar Quantizer baseline and compare both reconstructed outputs, CR, and RMSE side by side.

---

## 2. Architecture & File Structure

```text
web/
├── app.py                   # Single-page Streamlit UI
├── core/
│   ├── __init__.py
│   ├── bitstream.py         # write_bits, read_bits (8-bit byte packing)
│   ├── grayscale.py         # as_uint8_2d, bgr_to_grayscale
│   ├── quadtree.py          # Quadtree image/video encoder & decoder + Exp-Golomb
│   ├── uniform.py           # uniform_quantize (K=1..7) & coded bit calculation
│   ├── metrics.py           # compute_cr, compute_rmse, compute_video_rmse
│   └── media_processing.py  # Safe image/video decoding & MP4 reconstruction
├── utils/
│   ├── __init__.py
│   ├── validation.py        # Upload, Threshold, and K validation
│   └── visualization.py     # draw_quadtree_boundaries (red block outlines)
├── tests/
│   ├── __init__.py
│   └── test_algorithms.py   # Unit tests verifying parity with 52.ipynb
├── .streamlit/
│   └── config.toml          # Neutral grayscale theme configuration
├── requirements.txt         # Python dependencies
└── .gitignore
```

---

## 3. Reuse of Original Notebook Algorithms

All compression, decompression, quantization, and metric functions in `web/core/` and `web/utils/visualization.py` are extracted directly from `52.ipynb` without altering their mathematical behavior:
* **Quadtree (`core/quadtree.py`):** Uses `TILE = 64`, edge-replication padding (`pad_image`), depth-first `1`/`0` split/leaf flags, 8-bit leaf averages for images/I-frames, and Signed Exp-Golomb (Order 0) residual coding for video P-frames.
* **Uniform Quantizer (`core/uniform.py`):** Uses $\text{step} = 256 / 2^k$ for $k \in \{1 \dots 7\}$.
* **Metrics (`core/metrics.py`):** Computes $\text{CR} = \text{original\_bits} / \text{coded\_bits}$ and $\text{RMSE} = \sqrt{\text{mean}((x - \hat{x})^2)}$ (aggregated across video frames as $\sqrt{\text{mean}(\text{RMSE}_t^2)}$).

---

## 4. Installation & Local Execution

From the repository root:

```bash
pip install -r web/requirements.txt
streamlit run web/app.py
```

### Running the Test Suite

```bash
python -m unittest discover -s web/tests -p "test_*.py" -v
```

---

## 5. Deploying to Streamlit Community Cloud (via GitHub)

1. Push the repository (including the `web/` folder) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select your repository and branch, and set **Main file path** to `web/app.py`.
4. Click **Deploy**. Streamlit Cloud will automatically install dependencies from `web/requirements.txt`.

---

## 6. Supported Formats & Limitations

* **Supported Images:** `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`, `.webp`
* **Supported Videos:** `.mp4`, `.avi`, `.mov`, `.mkv`, `.wmv`
* **Limits:** Maximum upload size of `50 MB`; videos are capped at `225` frames / `15` seconds to prevent excessive memory and CPU usage.
* **Audio:** Processed grayscale and reconstructed videos do not retain the original audio track.
