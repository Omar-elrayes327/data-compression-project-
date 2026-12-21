# data-compression-project-
# Quadtree Image and Video Compression — Project Documentation

---

## 1. Project Overview

* **Project Name:** Data Compression Project — Team 52 (Quadtree Image & Video Compression)
* **General Idea and Purpose:** Digital images and videos contain a mix of smooth, uniform regions (such as clear skies, blank walls, or static backgrounds) and highly detailed regions (such as text, edges, or textures). Storing every single pixel with the same amount of data wastes space on the smooth areas. This project implements a **Quadtree compression** system from scratch in Python to adaptively compress grayscale images and videos by grouping smooth regions into large blocks and splitting detailed regions into smaller blocks.
* **Main Objectives:**
  1. Implement a complete, bit-level Quadtree encoder and decoder for grayscale images (`encode_image`, `decode_image`) and grayscale videos (`encode_video`, `decode_video`) without using any built-in compression libraries.
  2. Extend Quadtree compression to video by encoding the first frame as a standalone image and subsequent frames as frame-to-frame differences (residuals) coded with **Signed Exp-Golomb (Order 0)** variable-length codes.
  3. Study how changing the Quadtree quality **Threshold** affects Compression Ratio (CR), reconstruction error (RMSE), percentage of size reduction, bit-stream composition, and encoding/decoding execution time.
  4. Compare Quadtree compression against a **Uniform Scalar Quantizer** baseline using Rate–Distortion curves (RMSE vs. CR) and visual diagnostics (reconstructed images, reconstructed videos, and block-partition outlines).
  5. Record all experimental measurements in structured Excel tables and visualizations for reproducible analysis.
* **What the Project Does:** Starting from raw image and video datasets, the notebook [52.ipynb](file:///c:/Users/Omar-Elrayes/Downloads/data%20compression/data-compression-project-/52.ipynb) converts media to 8-bit grayscale, resizes them to standard dimensions, pads them into `64×64` tiles, encodes them into compact binary files on disk, decodes them back using only the binary files, measures compression and distortion metrics, and exports Excel tables, plots, reconstructed images/videos, and quadtree block-outline visualizations.
* **Expected Final Outcome:** A self-contained, verified compression pipeline that outperforms the Uniform Quantizer baseline on the Rate–Distortion curve (achieving lower visual error for the same compression ratio, or higher compression for the same error), along with complete experimental tables and visual evidence under the [results/](file:///c:/Users/Omar-Elrayes/Downloads/data%20compression/data-compression-project-/results) directory.

---

## 2. Problem Statement

> [!NOTE]
> This section preserves the original problem specification provided for the project.

### 1 · Data Selection & Preprocessing
* **Choose your data:** at least 20 photos you took, of at least 4 types (outdoor, indoor, text/documents, low light, ...), or at least 2 videos of 10 s or more: one from a still camera, one from a moving camera.
* Convert everything to **grayscale (8 bits per pixel)**.
* **Photos:** resize so the long side is at most `512` pixels.
* **Videos:** `320×180`, keep every 2nd frame (`15 frames/s`), at most `15 s`.
* No photos of people without their agreement, and nothing private.

### 2 · Rules for Every Team
1. Write the compressed data as bits in a real file. The compression ratio is computed from the file size on disk:
   $$\text{CR} = \frac{8 \times \text{pixels}}{\text{file bits}}$$
2. **Everything counts:** the decoder may use only the file, so the header (width, height, settings), codebook, tree, etc., are all inside it.
3. **Implement every compression step yourselves.** Allowed: Python, NumPy, OpenCV / imageio / Pillow (only to read images and frames and resize them), and Matplotlib. Not allowed: any ready-made compression (`cv2.imencode`, JPEG/PNG as output, `zlib`, `pickle`, `np.save`, k-means from scikit-learn or SciPy, etc.).
4. **Baseline:** Your baseline is the uniform quantizer from the lecture ($k = 1 \dots 7$ bits per pixel, $\text{step} = 256 / 2^k$). Your method must beat it.

### 3 · Required Top-Level Definitions & Functions
Work in a Python file or a Jupyter notebook. The required functions and these four names must be defined at the top level, with exactly these names and parameters:

```python
TEAM = 12  # your team number (52 in this project)
PROBLEM = 2  # 1, 2 or 3
DATA = "photos"  # "photos" or "videos"
SETTINGS = [0, 8, 16, 32, 64]  # at least 5 values of your setting
```

| Function | What it must do |
| :--- | :--- |
| `write_bits(bits, path)` | `bits` is a string of `'0'`/`'1'`. Pack 8 bits per byte (pad the last byte with `0`s), write the file, return the number of bits on disk. |
| `read_bits(path)` | Return all bits of the file as one string. |
| `encode_image(img, path, setting)` | `img`: 2-D `uint8` array of any size. Write the compressed file. |
| `decode_image(path)` | Return the 2-D `uint8` image, using only the file. |
| `encode_video(frames, path, setting)` | Video teams only. `frames` is a list of 2-D arrays. |
| `decode_video(path)` | Video teams only. Return the list of decoded 2-D arrays. |

### Measuring
For every setting, encode and decode the whole dataset and compute: total CR (all original bits / all file bits), RMSE over all pixels, and the worst file. Plot RMSE against CR for your method and the baseline on one graph (the **rate–distortion curve**): the lower curve is the better method.

### 4 · Problem 2 · Quadtree Compression
* **Idea:** Photos contain large areas that are almost flat (sky, walls) and small areas full of detail (edges, texture). A quadtree adapts the block size to the content: a block that is flat enough is stored as one value (its average); a block with detail is split into 4 quadrants, and each quadrant is checked again (recursion). Flat areas end as a few big blocks, detailed areas as many small ones.
* The **threshold** is the quality knob: a larger threshold accepts more blocks as flat, so fewer values are stored and the error grows (the largest error can reach the threshold). The price of the method is the tree itself: one bit per block to say "split" or "leaf".
* **Conventions:**
  * Pad the image to multiples of `64` by repeating its edge pixels, cut it into `64×64` tiles in reading order, and code each tile.
  * A block is a leaf if it is one pixel or $\max - \min \le \text{threshold}$; otherwise split it into top-left, top-right, bottom-left, bottom-right (in this order).
  * Bits, depth first: for every block larger than one pixel, `1` = split, `0` = leaf; after each leaf, its value $\lfloor \text{average} + 0.5 \rfloor$ in 8 bits.
  * Example (`threshold = 5`): the `4×4` block `[[50, 50, 52, 51], [50, 51, 200, 10], [90, 90, 92, 91], [91, 90, 90, 92]]` $\rightarrow$ split; top-left leaf `50`; top-right split into `52, 51, 200, 10`; bottom-left leaf `90`; bottom-right leaf `91`.
    Bits: `1 0 00110010 1 00110100 00110011 11001000 00001010 0 01011010 0 01011011` = `61` bits instead of `128`.

| Function | What it must do |
| :--- | :--- |
| `pad_image(img, tile)` | Repeat the edge pixels so both sides become multiples of `tile`. |
| `encode_block(block, threshold)` | Bits of one square block (side a power of 2), as above. |
| `decode_block(bits, pos, size)` | Read one block of side `size` starting at `pos`; return `(block, next_pos)`. |

* **Video:** Code the first frame as an image; for every later frame, build the tree on the difference from the previous reconstructed frame and code each leaf's rounded average difference with signed Exp-Golomb (order 0).
* **Report Questions:** What share of your files is split/leaf bits, and how does it change with the threshold? Show the block outlines on 3 images. When does the image look blocky, and does the RMSE show it?

---

## 3. Project Structure

The repository is organized around a single main Jupyter Notebook, supporting specification/reference text files, the raw image and video datasets, and the generated experimental outputs.

```text
data-compression-project-/
├── 52.ipynb                         # Main notebook: implementation, tests, experiments, plots
├── README.md                        # Minimal repository title ("# data-compression-project-")
├── LICENSE                          # Project license file
├── Experiment design document.txt   # Experimental plan: objectives, factors, tables, plots
├── refrences.txt                    # Source URLs for internet test images (Wikimedia, Unsplash, Kodak)
├── Experiment dataset/              # Input media dataset
│   ├── Images/                      # 70 image files across 6 subfolders (Abdallah, Hazem, Hussen,
│   │                                #   more (internet ), Omar, Saif)
│   └── Video/                       # 3 MP4 videos (VID_20260404_152855.mp4, VID_20261104_083008.mp4,
│                                    #   VID_20261126_185856_509.mp4)
└── results/                         # Generated experimental outputs
    ├── figures/                     # Quadtree block-outline images (Threshold = 20) & figure PNGs
    ├── matrices/                    # Raw grayscale pixel matrices (.txt) for processed images
    ├── reconstructed/               # Reconstructed images (t=20) and demo videos (t=10)
    ├── tables/                      # Excel (.xlsx) benchmark tables
    └── visualizations/              # Summary comparison plots (Rate-Distortion, Time, Size Reduction)
```

### Component Relationships & README Comparison
* **[README.md](file:///c:/Users/Omar-Elrayes/Downloads/data%20compression/data-compression-project-/README.md):** Currently contains only a single heading (`# data-compression-project-`) with no technical description, setup instructions, or usage details. Therefore, all technical explanations in this documentation are derived directly from [52.ipynb](file:///c:/Users/Omar-Elrayes/Downloads/data%20compression/data-compression-project-/52.ipynb), [Experiment design document.txt](file:///c:/Users/Omar-Elrayes/Downloads/data%20compression/data-compression-project-/Experiment%20design%20document.txt), and the saved artifacts in [results/](file:///c:/Users/Omar-Elrayes/Downloads/data%20compression/data-compression-project-/results).
* **[52.ipynb](file:///c:/Users/Omar-Elrayes/Downloads/data%20compression/data-compression-project-/52.ipynb):** Contains the entire codebase—from low-level bit I/O and Quadtree recursion to the experimental loops that read from `Experiment dataset/` and write into `results/`.
* **[Experiment design document.txt](file:///c:/Users/Omar-Elrayes/Downloads/data%20compression/data-compression-project-/Experiment%20design%20document.txt):** Defines the experimental protocol (independent variables `Threshold` and `K`, measured metrics, required Excel tables, and required plots) that the final cells of `52.ipynb` implement.
* **[refrences.txt](file:///c:/Users/Omar-Elrayes/Downloads/data%20compression/data-compression-project-/refrences.txt):** Lists the external image sources (Wikimedia Commons, Unsplash, and the Kodak lossless image suite) used in the `more (internet )` image folder.

---

## 4. Methodology & Workflow

In plain terms, **Quadtree compression** works like a magnifying glass that only zooms in where needed:
1. **Divide into fixed tiles:** Any image (or video frame) is first padded at the bottom and right edges so its height and width are multiples of `64`, then sliced into `64×64` square tiles.
2. **Check uniformity:** For each `64×64` tile, the algorithm checks the difference between the brightest pixel ($\max$) and darkest pixel ($\min$).
   * If $\max - \min \le \text{threshold}$, the region is considered "flat enough." Instead of saving all 4,096 pixels, it writes a single `0` bit (meaning **leaf**) followed by one average pixel value.
   * If $\max - \min > \text{threshold}$, the region has too much detail. It writes a `1` bit (meaning **split**), divides the square into four smaller quadrants (**top-left, top-right, bottom-left, bottom-right**), and repeats the same check recursively down to single `1×1` pixels if necessary.
3. **Video extension (I-frame + P-frames):** Videos rarely change completely from one frame to the next. So the first frame (**I-frame**) is compressed as a regular image, and every following frame (**P-frame**) subtracts the *previously reconstructed* frame from the current frame. Because most pixel differences are near zero, the residual tree has larger flat regions, and each leaf value is stored using **Signed Exp-Golomb (Order 0)** coding—a variable-length binary code that uses very few bits for small numbers like `0`, `-1`, and `+1`.

### End-to-End Execution Flow

```text
[Raw Images / MP4 Videos]
        │
        ▼  (Grayscale conversion + Resizing: max side 512px for images; 320×180 @ 15fps for videos)
[2-D uint8 NumPy Arrays]
        │
        ▼  (Edge-padding to multiples of 64 + Splitting into 64×64 tiles)
[Quadtree Encoder] ──► [40-bit / 56-bit Header + Depth-First Bitstream] ──► [write_bits() -> .bin file]
        │                                                                            │
        ▼                                                                            ▼
[Uniform Quantizer Baseline]                                               [read_bits() <- .bin file]
        │                                                                            │
        ▼                                                                            ▼
[Rate–Distortion Comparison] ◄── (RMSE, CR, Size Reduction, Timings) ◄── [Quadtree Decoder]
        │
        ▼
[Excel Tables (.xlsx) + Plots (.png) + Reconstructed Images/Videos + Block Outlines]
```

---

## 5. Code Explanation

The notebook [52.ipynb](file:///c:/Users/Omar-Elrayes/Downloads/data%20compression/data-compression-project-/52.ipynb) is structured into 26 cells (markdown headers and code cells). Below is a stage-by-stage walkthrough in its actual execution order.

### Stage 1: Imports, Configuration & Bit-Level File I/O (Cells 0–4)
* **What happens:** Imports `os`, `numpy`, `matplotlib.pyplot`, `pandas`, `cv2` (OpenCV), `pathlib.Path`, `time`, and `google.colab.drive`. Defines the required top-level constants:
  * `TEAM = 52`, `PROBLEM = 2`, `DATA = ["videos", "images"]`, `SETTINGS = [0, 8, 16, 32, 64]`, `TILE = 64`, `MAX_SIDE = 512`.
* **Bit Packing (`write_bits`, `read_bits`):** Because computers store files in whole **bytes** (8 bits at a time), a bitstream whose length is not a multiple of 8 cannot be written directly.
  * `write_bits(bits, path)` pads the `'0'`/`'1'` string with trailing `'0'`s to the next multiple of 8, converts every 8-character chunk into a byte, writes it to disk in binary mode (`"wb"`), and returns the exact number of bits written on disk (`len(data) * 8`).
  * `read_bits(path)` reads the binary file back and formats every byte into an 8-bit `'0'`/`'1'` string.
* **Why it matters:** Ensures that compression ratios are measured honestly from real file sizes on disk, including any byte-alignment padding.

### Stage 2: Dataset Loading & Grayscale Preprocessing (Cells 5–6)
* **Functions:** `as_uint8_2d`, `load_image`, `load_dataset`, `load_video`.
* **What happens:**
  * `load_image(path, max_side=512)` reads an image in grayscale (`cv2.IMREAD_GRAYSCALE`). If its longest side exceeds `512` pixels, it scales the image down proportionally using area interpolation (`cv2.INTER_AREA`).
  * `load_dataset(folder)` scans both the root folder and one level of category subfolders, returning `(category, filename, image_array)` tuples.
  * `load_video(video_path, max_frames=225)` opens a video with `cv2.VideoCapture`, keeps every 2nd frame (`frame_idx % 2 == 0`) to halve a ~30 fps video to 15 fps, converts each kept frame to grayscale, resizes it strictly to `320×180`, and stops at `225` frames (15 seconds at 15 fps).

### Stage 3: Edge-Padding & 64×64 Tile Decomposition (Cells 7–8)
* **Functions:** `padded_size`, `pad_image`, `split_into_tiles`, `assemble_tiles`, `reconstruct_image`.
* **What happens:** Quadtree splitting requires square blocks whose side length is a power of 2 (like `64`, `32`, `16`, `8`, `4`, `2`, `1`). Real images rarely have dimensions that are multiples of `64`.
  * `pad_image(img, tile=64)` extends the bottom and right edges by repeating the border pixels (`np.pad(..., mode="edge")`) until both height and width are multiples of `64`. Repeating edge pixels avoids introducing sharp artificial black borders that would force unnecessary quadtree splits.
  * `split_into_tiles` slices the padded image into `64×64` blocks in reading order (left-to-right, top-to-bottom).
  * `reconstruct_image` stitches decoded tiles back together (`assemble_tiles`) and crops (`full[:height, :width]`) back to the original image dimensions.

### Stage 4: Signed Exp-Golomb Coding, Order 0 (Cells 9–10)
* **Functions:** `to_unsigned`, `to_signed`, `exp_golomb_encode`, `exp_golomb_decode`.
* **What happens:** Video frame differences (residuals) can be negative or positive (from `-255` to `+255`), and most differences are `0` or very close to `0`.
  * `to_unsigned(q)` maps signed integers to non-negative integers by interleaving: `0 -> 0`, `-1 -> 1`, `+1 -> 2`, `-2 -> 3`, `+2 -> 4`, etc. `to_signed(u)` reverses this mapping.
  * `exp_golomb_encode(n, k=0)` encodes a non-negative integer `n` by taking the binary representation of `n + 1` (say `L` bits long) and prepending `L - 1` zeros. For example, `0` takes just `1` bit (`"1"`), `1` takes `3` bits (`"010"`), and `2` takes `3` bits (`"011"`).
  * `exp_golomb_decode(bits, pos, k=0)` counts leading zeros to know how many bits to read next, then converts back to the integer and returns `(value, next_pos)`.

### Stage 5: Image Quadtree Compression & Decompression (Cells 11–12)
* **Functions:** `encode_block_parts`, `encode_block`, `decode_block`.
* **What happens:**
  * **Encoding (`encode_block_parts`):**
    1. **Base case (`size == 1`):** A single `1×1` pixel cannot be split further, so no flag bit is needed—its 8-bit intensity is written directly.
    2. **Leaf check:** If `max(block) - min(block) <= threshold`, write flag `"0"` followed by the rounded average $\lfloor \text{mean} + 0.5 \rfloor$ clamped to `0..255` in 8 bits.
    3. **Recursive split:** Otherwise, write flag `"1"` and recursively encode the four `half × half` quadrants in order: Top-Left (`TL`), Top-Right (`TR`), Bottom-Left (`BL`), Bottom-Right (`BR`).
  * **Decoding (`decode_block`):** Mirrors the encoder. At `size == 1`, it reads 8 bits directly. Otherwise, it reads 1 flag bit: `"0"` fills a `size × size` block with the decoded 8-bit value; `"1"` recursively decodes `TL`, `TR`, `BL`, `BR` and stacks them back together.

### Stage 6: Video Residual Quadtree Coding (Cells 13–14)
* **Functions:** `encode_residual_block_parts`, `decode_residual_block`.
* **What happens:** Similar to image quadtree coding, but operates on `int16` difference blocks (`current_frame - previous_reconstructed_frame`).
  * Instead of fixed 8-bit leaf values, each leaf value (rounded average difference) is encoded with `exp_golomb_encode(to_unsigned(val), 0)`.
  * **Crucial design detail:** `encode_residual_block_parts` returns the *exact reconstructed residual block* (`int16`). This allows the encoder to reconstruct the exact same reference frame that the decoder will see, preventing **drift** (accumulating errors across frames).

### Stage 7: End-to-End File Coding Pipelines (Cells 15–16)
* **Functions:** `encode_image`, `decode_image`, `encode_video`, `decode_video`.
* **Binary File Formats (Headers):**
  * **Image File Header (40 bits):** `Height (16 bits)` + `Width (16 bits)` + `Threshold (8 bits)`, followed by the depth-first quadtree bitstreams of all `64×64` tiles.
  * **Video File Header (56 bits):** `Frame count (16 bits)` + `Height (16 bits)` + `Width (16 bits)` + `Threshold (8 bits)`, followed by:
    1. Frame 0 (I-frame) encoded as an image.
    2. Frames `1 .. N-1` (P-frames), each computing `diff = cur_padded - prev_rec`, encoding the residual tiles, and updating `prev_rec = clip(prev_rec + diff_rec, 0, 255)`.

### Stage 8: Baseline Quantizer, Metrics & Validation Tests (Cells 17–18)
* **Baseline (`uniform_quantize`):** Implements the lecture's uniform scalar quantizer with step size $\text{step} = 256 / 2^k$ for $k \in \{1 \dots 7\}$, mapping each pixel to the midpoint of its quantization bin: $\lfloor (\lfloor x / \text{step} \rfloor + 0.5) \cdot \text{step} \rfloor$.
* **Distortion Metric (`compute_rmse`):** Computes Root Mean Square Error: $\sqrt{\text{mean}((x - \hat{x})^2)}$.
* **Unit Tests (`run_tests`):** Verifies:
  1. The official `4×4` example matrix at `threshold=5` produces the exact 61-bit string specified in the problem statement.
  2. `write_bits` / `read_bits` byte-padding round-trip (`61` bits $\rightarrow$ `64` bits on disk).
  3. Lossless (`threshold=0`) `encode_image` / `decode_image` across edge-case dimensions `(1,1)`, `(64,64)`, `(65,64)`, `(100,37)`.
  4. Lossless (`threshold=0`) and lossy (`threshold=16`) `encode_video` / `decode_video` on synthetic `180×320` frames.
  5. Signed Exp-Golomb round-trip across positive, negative, and zero values.
* **Quick 64×64 Comparison:** Compares Quadtree (`threshold=32`) vs. Uniform Quantizer (`k=4` bits) on a synthetic `64×64` image with a gradient, flat square, and high-contrast detail square.

### Stage 9: Full Experiment, Analysis Plots & Video Reconstruction (Cells 19–25)
* **Cell 20 (Main Experiment):** Mounts Google Drive (`/content/drive/MyDrive/Experiment dataset`), iterates over all found images and videos, runs Quadtree across `THRESHOLDS = [0, 5, 10, 20, 35, 50]` and Uniform Quantizer across `K_VALUES = [2, 4, 8, 16, 32]`, saves raw matrices, saves `t=20` reconstructed images and red quadtree block-outline images (`draw_quadtree_boundaries`), and exports Excel tables.
* **Cell 22 & 23 (Analysis & Plotting):** Groups results by `Threshold` and `K` to generate plots for Rate–Distortion, Threshold vs. CR/RMSE, Size Reduction, Execution Time, and Bit Overhead Share.
* **Cell 25 (Video Reconstruction):** Decodes compressed video streams at `Threshold=10` and writes playable grayscale `.mp4` files (`15.0` fps, `mp4v` codec) under `results/reconstructed/videos/`.


---

## 6. Results & Outputs

All experimental outputs are stored under [results/](file:///c:/Users/Omar-Elrayes/Downloads/data%20compression/data-compression-project-/results).

### 1. Summary of Measured Results (from Saved Excel Tables)

#### A. Image Quadtree Performance ([Table_quadtree_images.xlsx](file:///c:/Users/Omar-Elrayes/Downloads/data%20compression/data-compression-project-/results/tables/Table_quadtree_images.xlsx))
Measured across **63 unique images** (378 total rows across 6 thresholds; average original size = `1,393,001.65` bits):

| Threshold | Mean Coded Bits | Mean RMSE | Mean CR | Mean Size Reduction (%) | Mean Total Time (s) | Encode Time (s) | Decode Time (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 1,247,380.32 | 0.0000 | 1.5000 | 9.46% | 1.4269 | 0.5616 | 0.8653 |
| **5** | 710,218.67 | 0.7893 | 3.1904 | 47.70% | 0.9258 | 0.4381 | 0.4878 |
| **10** | 551,082.92 | 1.4825 | 4.9550 | 59.27% | 0.7709 | 0.3794 | 0.3915 |
| **20** | 402,681.90 | 2.8623 | 9.5724 | 70.11% | 0.6009 | 0.3076 | 0.2933 |
| **35** | 284,827.17 | 4.9015 | 16.1338 | 78.63% | 0.4780 | 0.2601 | 0.2178 |
| **50** | 207,271.62 | 7.0258 | 27.5858 | 84.24% | 0.3879 | 0.2276 | 0.1603 |

#### B. Video Quadtree Performance ([Table_quadtree_videos.xlsx](file:///c:/Users/Omar-Elrayes/Downloads/data%20compression/data-compression-project-/results/tables/Table_quadtree_videos.xlsx))
Measured across **3 videos** (`VID_20261104_083008.mp4`, `VID_20261219_231913.mp4`, `VID_20261219_231945.mp4`, 18 total rows; average `160` frames per video, `73,728,000` original bits):

| Threshold | Mean Coded Bits | Mean RMSE | Mean CR | Mean Size Reduction (%) | Mean Total Time (s) | Encode Time (s) | Decode Time (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 41,637,213.33 | 0.0000 | 1.7119 | 41.24% | 118.6243 | 72.3049 | 46.3195 |
| **5** | 18,822,093.33 | 1.1135 | 4.3289 | 75.72% | 48.8572 | 32.3933 | 16.4639 |
| **10** | 14,038,749.33 | 1.8982 | 6.4812 | 82.83% | 34.1393 | 22.1388 | 12.0005 |
| **20** | 9,790,240.00 | 3.4589 | 11.1100 | 88.84% | 23.9835 | 16.6504 | 7.3330 |
| **35** | 6,460,258.67 | 5.8417 | 21.3909 | 93.05% | 17.0144 | 12.4754 | 4.5390 |
| **50** | 4,504,040.00 | 8.2090 | 38.7562 | 95.31% | 13.4316 | 9.7853 | 3.6463 |

#### C. Quadtree vs. Uniform Quantizer on Images ([Table_uni_quad_images.xlsx](file:///c:/Users/Omar-Elrayes/Downloads/data%20compression/data-compression-project-/results/tables/Table_uni_quad_images.xlsx))
Measured across **63 images × 6 thresholds × 5 `K` values** (1,890 rows):

| Uniform `K` (`k_safe`) | Uniform Mean CR | Uniform Mean RMSE | Nearest Comparable Quadtree Setting | Quadtree Mean CR | Quadtree Mean RMSE |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `K=2, 4` (`k_safe=1`) | 8.0000 | 39.0301 | `Threshold = 20` | 9.5724 | 2.8623 |
| `K=8` (`k_safe=2`) | 4.0000 | 20.4900 | `Threshold = 10` | 4.9550 | 1.4825 |
| `K=16` (`k_safe=4`) | 2.0000 | 4.9847 | `Threshold = 5` | 3.1904 | 0.7893 |
| `K=32` (`k_safe=7`) | 1.1429 | 0.6936 | `Threshold = 0` | 1.5000 | 0.0000 |

### 2. Practical Meaning of the Results
* **Quadtree decisively beats the Uniform Quantizer baseline:** At roughly `4×–5×` compression, Quadtree achieves a mean RMSE of `1.48`, whereas the Uniform Quantizer suffers an RMSE of `20.49`. At `8×–9.6×` compression, Quadtree maintains a mean RMSE of `2.86`, compared to `39.03` for the Uniform Quantizer.
* **Effect of Threshold:** Increasing `Threshold` allows larger blocks to be treated as uniform, which sharply increases Compression Ratio (from `1.50×` to `27.59×` on images, and `1.71×` to `38.76×` on videos) and speeds up both encoding and decoding (because fewer recursive splits are needed), at the cost of gradually increasing RMSE.
* **Lossless Mode (`Threshold = 0`):** Both images and videos achieve exact pixel-for-pixel reconstruction (`RMSE = 0.0000`) while still reducing file size (`1.50×` CR on images, `1.71×` CR on videos) by collapsing truly constant regions.

### 3. Visualizations & Reconstructed Artifacts
* **Visualizations ([results/visualizations/](file:///c:/Users/Omar-Elrayes/Downloads/data%20compression/data-compression-project-/results/visualizations)):** Contains 6 summary PNG plots (`Rate_Distortion_Curve.png`, `Rate_Distortion_Comparison.png`, `Threshold_vs_CR_RMSE.png`, `Threshold_vs_CR_RMSE (2).png`, `Threshold_vs_Size_Reduction.png`, `Execution_Time_Comparison.png`).
* **Block-Outline Figures ([results/figures/images/](file:///c:/Users/Omar-Elrayes/Downloads/data%20compression/data-compression-project-/results/figures/images)):** Contains 69 PNGs showing red quadtree block boundaries overlaid on images at `Threshold = 20`, visually demonstrating large blocks in flat areas and dense small blocks along edges and text.
* **Reconstructed Outputs ([results/reconstructed/](file:///c:/Users/Omar-Elrayes/Downloads/data%20compression/data-compression-project-/results/reconstructed)):** Contains reconstructed PNG images at `Threshold = 20` and 4 reconstructed grayscale `.mp4` videos at `Threshold = 10` (`VID_20261104_083008_rec_t10.mp4`, `VID_20261219_231913_rec_t10.mp4`, `VID_20261219_231945_rec_t10.mp4`, plus a duplicate `(1)` file).
* **Expected vs. Actual Files on Disk:** Cell 20 includes code to generate `Table_uni_quad_videos.xlsx` and `results/figures/videos/`, and Cell 20/22 write into `results/reconstructed/images/` and `results/reconstructed/videos/`. On disk, `Table_uni_quad_videos.xlsx` and `results/figures/videos/` are not present, and the reconstructed image/video files sit directly inside `results/reconstructed/` (while `results/reconstructed/images/` and `results/reconstructed/videos/` are empty), reflecting how the outputs were exported from Google Colab.

---

## 7. Technologies & Libraries

| Technology / Library | Purpose in the Project |
| :--- | :--- |
| **Python 3** | Core programming language for all compression, decompression, bit packing, and experiment logic. |
| **NumPy** | Fast 2-D matrix operations, grayscale `uint8` / `int16` array handling, edge-padding (`np.pad`), min/max/mean calculations, and RMSE computation. |
| **OpenCV (`cv2`)** | Reading images/videos in grayscale, resizing frames (`320×180`) and images (max side `512`), drawing red quadtree block boundaries, and writing reconstructed `.mp4` videos. |
| **Pandas** | Organizing per-image and per-video experimental metrics into DataFrames, grouping by `Threshold` and `K`, and exporting `.xlsx` Excel tables. |
| **Matplotlib** | Generating Rate–Distortion curves, dual-axis Threshold vs. CR/RMSE plots, size reduction plots, and execution time graphs. |
| **Jupyter Notebook / Google Colab** | Interactive execution environment (`52.ipynb`) combining documentation, unit tests, Google Drive dataset mounting, and inline visual outputs. |
| **Python Standard Library (`os`, `pathlib`, `time`)** | File-system traversal, path management, binary file I/O, and high-resolution encode/decode timing (`time.perf_counter`). |

---

## 8. Conclusion

This project successfully implements an end-to-end **Quadtree compression** system for both grayscale images and videos from first principles, adhering to bit-level file storage without relying on built-in compression codecs. By combining adaptive spatial block partitioning (`64×64` tiles down to `1×1` pixels) with closed-loop inter-frame residual coding and Signed Exp-Golomb (Order 0) entropy coding for video, the implementation achieves exact lossless reconstruction at `Threshold = 0` and high compression ratios (up to `27.59×` on images and `38.76×` on videos at `Threshold = 50`) with low distortion. Across all tested settings, Quadtree substantially outperforms the Uniform Scalar Quantizer baseline on the Rate–Distortion curve, confirming that adapting block resolution to local image detail is far more efficient than uniformly reducing bit depth across every pixel.
