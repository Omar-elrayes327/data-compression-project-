"""Streamlit single-page web application for Quadtree & Uniform compression."""

import os
import sys
import tempfile
from pathlib import Path

import streamlit as st

# Ensure `web/` is on sys.path whether run as `streamlit run web/app.py` or `streamlit run app.py`
WEB_DIR = Path(__file__).resolve().parent
if str(WEB_DIR) not in sys.path:
    sys.path.insert(0, str(WEB_DIR))

from core.media_processing import (  # noqa: E402
    decode_uploaded_image,
    decode_uploaded_video,
    frames_to_mp4_bytes,
)
from core.metrics import compute_cr, compute_rmse, compute_video_rmse  # noqa: E402
from core.quadtree import decode_image, decode_video, encode_image, encode_video  # noqa: E402
from core.uniform import (  # noqa: E402
    SUPPORTED_K_VALUES,
    uniform_coded_bits,
    uniform_quantize,
)
from utils.validation import validate_k, validate_threshold, validate_upload  # noqa: E402
from utils.visualization import draw_quadtree_boundaries  # noqa: E402


st.set_page_config(
    page_title="Quadtree Media Compression",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Subtle minimal styling for consistent spacing and neutral palette
st.markdown(
    """
    <style>
    .block-container {
        max-width: 1120px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .metric-note {
        font-size: 0.85rem;
        color: #555555;
        margin-top: -0.4rem;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _reset_downstream_state():
    """Clear compression and comparison results when a new file is uploaded."""
    for key in ["qt_result", "uni_result"]:
        st.session_state.pop(key, None)


def _run_quadtree_image(gray_img, threshold):
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as tmp:
            tmp_path = tmp.name
        coded_bits = encode_image(gray_img, tmp_path, threshold)
        rec_img = decode_image(tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    orig_bits = int(gray_img.size) * 8
    cr = compute_cr(orig_bits, coded_bits)
    rmse = compute_rmse(gray_img, rec_img)
    blocks_img = draw_quadtree_boundaries(gray_img, threshold)
    return {
        "type": "image",
        "threshold": threshold,
        "coded_bits": coded_bits,
        "orig_bits": orig_bits,
        "cr": cr,
        "rmse": rmse,
        "rec": rec_img,
        "blocks": blocks_img,
    }


def _run_quadtree_video(frames, fps, threshold):
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as tmp:
            tmp_path = tmp.name
        coded_bits = encode_video(frames, tmp_path, threshold)
        rec_frames = decode_video(tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    orig_bits = int(frames[0].size) * len(frames) * 8
    cr = compute_cr(orig_bits, coded_bits)
    rmse = compute_video_rmse(frames, rec_frames)
    blocks_frame0 = draw_quadtree_boundaries(frames[0], threshold)
    rec_mp4 = frames_to_mp4_bytes(rec_frames, fps=fps)
    return {
        "type": "video",
        "threshold": threshold,
        "coded_bits": coded_bits,
        "orig_bits": orig_bits,
        "cr": cr,
        "rmse": rmse,
        "rec_frames": rec_frames,
        "rec_mp4": rec_mp4,
        "blocks_frame0": blocks_frame0,
        "fps": fps,
    }


def _run_uniform_image(gray_img, k):
    rec_img = uniform_quantize(gray_img, k)
    orig_bits = int(gray_img.size) * 8
    coded_bits = uniform_coded_bits(gray_img.size, k)
    cr = compute_cr(orig_bits, coded_bits)
    rmse = compute_rmse(gray_img, rec_img)
    return {
        "type": "image",
        "k": k,
        "coded_bits": coded_bits,
        "cr": cr,
        "rmse": rmse,
        "rec": rec_img,
    }


def _run_uniform_video(frames, fps, k):
    rec_frames = [uniform_quantize(f, k) for f in frames]
    orig_bits = int(frames[0].size) * len(frames) * 8
    coded_bits = uniform_coded_bits(frames[0].size * len(frames), k)
    cr = compute_cr(orig_bits, coded_bits)
    rmse = compute_video_rmse(frames, rec_frames)
    rec_mp4 = frames_to_mp4_bytes(rec_frames, fps=fps)
    return {
        "type": "video",
        "k": k,
        "coded_bits": coded_bits,
        "cr": cr,
        "rmse": rmse,
        "rec_mp4": rec_mp4,
    }


# ============================================================
# Header
# ============================================================
st.title("Quadtree Image & Video Compression")
st.caption(
    "Upload a grayscale or color image/video to compress it using adaptive Quadtree "
    "partitioning and compare the result against a Uniform Quantizer baseline."
)

# ============================================================
# Section 1: Upload Media
# ============================================================
st.header("1. Upload Media")
uploaded_file = st.file_uploader(
    "Choose an image (.png, .jpg, .jpeg, .bmp, .tif, .tiff, .webp) or video (.mp4, .avi, .mov, .mkv, .wmv)",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp", "mp4", "avi", "mov", "mkv", "wmv"],
)

if uploaded_file is None:
    _reset_downstream_state()
    st.session_state.pop("media_data", None)
    st.info("Upload an image or video file above to begin.")
    st.stop()

# Validate and decode only when a new file is uploaded
file_sig = (uploaded_file.name, uploaded_file.size)
if st.session_state.get("media_sig") != file_sig:
    _reset_downstream_state()
    try:
        media_type, ext = validate_upload(uploaded_file)
        raw_bytes = uploaded_file.getvalue()
        if media_type == "image":
            preview_rgb, gray_img = decode_uploaded_image(raw_bytes)
            st.session_state["media_data"] = {
                "type": "image",
                "preview_rgb": preview_rgb,
                "gray": gray_img,
                "shape": gray_img.shape,
            }
        else:
            frames, fps, was_truncated, trunc_msg = decode_uploaded_video(raw_bytes, suffix=ext)
            gray_mp4 = frames_to_mp4_bytes(frames, fps=fps)
            st.session_state["media_data"] = {
                "type": "video",
                "raw_bytes": raw_bytes,
                "frames": frames,
                "gray_mp4": gray_mp4,
                "fps": fps,
                "shape": frames[0].shape,
                "was_truncated": was_truncated,
                "trunc_msg": trunc_msg,
            }
        st.session_state["media_sig"] = file_sig
    except ValueError as err:
        st.error(str(err))
        st.stop()
    except Exception:
        st.error("An unexpected error occurred while reading the uploaded file. Please try another file.")
        st.stop()

media = st.session_state["media_data"]

if media["type"] == "image":
    h, w = media["shape"]
    st.caption(f"Detected **Image** — Resolution: `{w} × {h}` pixels (8-bit grayscale)")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Upload")
        st.image(media["preview_rgb"], use_container_width=True)
    with col2:
        st.subheader("Grayscale Input")
        st.image(media["gray"], clamp=True, use_container_width=True)
else:
    h, w = media["shape"]
    n_frames = len(media["frames"])
    st.caption(
        f"Detected **Video** — Resolution: `{w} × {h}` pixels | "
        f"Frames: `{n_frames}` | Frame rate: `{media['fps']:.2f} fps`"
    )
    st.info("Note: Processed grayscale and reconstructed videos do not retain the original audio track.")
    if media["was_truncated"]:
        st.warning(media["trunc_msg"])
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Upload")
        st.video(media["raw_bytes"])
    with col2:
        st.subheader("Grayscale Input")
        st.video(media["gray_mp4"])

st.divider()

# ============================================================
# Section 2: Quadtree Compression
# ============================================================
st.header("2. Quadtree Compression")
st.write(
    "Enter a **Threshold** between `0` and `255`. Smaller thresholds preserve fine detail "
    "(lower error, lower compression), while larger thresholds merge broader regions into single blocks "
    "(higher compression, higher error)."
)

qt_col1, qt_col2 = st.columns([2, 1])
with qt_col1:
    threshold_raw = st.text_input(
        "Threshold (integer 0–255)",
        value="20",
        help="0 = lossless; typical values: 5, 10, 20, 35, 50",
    )

compress_clicked = st.button("Compress", type="primary")

if compress_clicked:
    try:
        threshold_val = validate_threshold(threshold_raw)
        with st.spinner("Running Quadtree compression and decompression..."):
            if media["type"] == "image":
                st.session_state["qt_result"] = _run_quadtree_image(media["gray"], threshold_val)
            else:
                st.session_state["qt_result"] = _run_quadtree_video(
                    media["frames"], media["fps"], threshold_val
                )
            st.session_state.pop("uni_result", None)
    except ValueError as err:
        st.error(str(err))
    except Exception:
        st.error("Quadtree compression failed. Please check your input and try again.")

qt = st.session_state.get("qt_result")
if qt is not None:
    m1, m2 = st.columns(2)
    with m1:
        st.metric("Compression Ratio (CR)", f"{qt['cr']:.2f}×")
        st.markdown(
            '<div class="metric-note">Original bits divided by compressed file bits on disk. Higher means smaller file size.</div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.metric("Root Mean Square Error (RMSE)", f"{qt['rmse']:.2f}")
        st.markdown(
            '<div class="metric-note">Average pixel intensity difference (0–255 scale). Lower means closer to the original.</div>',
            unsafe_allow_html=True,
        )

    if qt["type"] == "image":
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Grayscale Input")
            st.image(media["gray"], clamp=True, use_container_width=True)
        with c2:
            st.subheader("Quadtree Block Structure")
            st.image(qt["blocks"], use_container_width=True)
            st.caption("Red lines show how the image was adaptively split into variable-size blocks.")
        with c3:
            st.subheader("Reconstructed Output")
            st.image(qt["rec"], clamp=True, use_container_width=True)
            st.caption("Decoded image using only the compressed binary file.")
    else:
        st.caption("Video RMSE is aggregated across all frames as $\\sqrt{\\text{mean}(\\text{RMSE}_t^2)}$.")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Grayscale Input")
            st.video(media["gray_mp4"])
        with c2:
            st.subheader("Block Structure (Frame 1)")
            st.image(qt["blocks_frame0"], use_container_width=True)
            st.caption("Red lines show Quadtree block boundaries on the first frame (I-frame).")
        with c3:
            st.subheader("Reconstructed Video")
            st.video(qt["rec_mp4"])
            st.caption("Decoded video using only the compressed binary file.")

    st.divider()

    # ============================================================
    # Section 3: Uniform Compression & Comparison
    # ============================================================
    st.header("3. Uniform Compression & Comparison")
    st.write(
        "Compare Quadtree against the **Uniform Scalar Quantizer** baseline, which reduces every pixel "
        "uniformly to `K` bits per pixel (`K = 1..7`)."
    )

    k_val = st.selectbox(
        "Select K (bits per pixel)",
        options=SUPPORTED_K_VALUES,
        index=3,  # Default K = 4
    )
    compare_clicked = st.button("Compare")

    if compare_clicked:
        try:
            k_valid = validate_k(k_val)
            with st.spinner("Running Uniform Quantizer and comparing..."):
                if media["type"] == "image":
                    st.session_state["uni_result"] = _run_uniform_image(media["gray"], k_valid)
                else:
                    st.session_state["uni_result"] = _run_uniform_video(
                        media["frames"], media["fps"], k_valid
                    )
        except ValueError as err:
            st.error(str(err))
        except Exception:
            st.error("Uniform comparison failed. Please try again.")

    uni = st.session_state.get("uni_result")
    if uni is not None:
        st.subheader("Side-by-Side Comparison")

        # Metrics table
        st.table(
            {
                "Metric": ["Compression Ratio (CR)", "RMSE (Distortion)"],
                f"Quadtree (Threshold = {qt['threshold']})": [
                    f"{qt['cr']:.2f}×",
                    f"{qt['rmse']:.2f}",
                ],
                f"Uniform (K = {uni['k']} bpp)": [
                    f"{uni['cr']:.2f}×",
                    f"{uni['rmse']:.2f}",
                ],
            }
        )

        # Visual comparison
        ref_col, qt_col, uni_col = st.columns(3)
        if media["type"] == "image":
            with ref_col:
                st.markdown("**Original Grayscale (Reference)**")
                st.image(media["gray"], clamp=True, use_container_width=True)
            with qt_col:
                st.markdown(f"**Quadtree (Threshold = {qt['threshold']})**")
                st.image(qt["rec"], clamp=True, use_container_width=True)
            with uni_col:
                st.markdown(f"**Uniform (K = {uni['k']} bpp)**")
                st.image(uni["rec"], clamp=True, use_container_width=True)
        else:
            with ref_col:
                st.markdown("**Original Grayscale (Reference)**")
                st.video(media["gray_mp4"])
            with qt_col:
                st.markdown(f"**Quadtree (Threshold = {qt['threshold']})**")
                st.video(qt["rec_mp4"])
            with uni_col:
                st.markdown(f"**Uniform (K = {uni['k']} bpp)**")
                st.video(uni["rec_mp4"])

        # Concise, neutral trade-off explanation
        higher_cr = "Quadtree" if qt["cr"] > uni["cr"] else ("Uniform" if uni["cr"] > qt["cr"] else "Both methods (tied)")
        lower_rmse = "Quadtree" if qt["rmse"] < uni["rmse"] else ("Uniform" if uni["rmse"] < qt["rmse"] else "Both methods (tied)")
        st.info(
            f"**Comparison Summary:** **{higher_cr}** achieved the higher compression ratio "
            f"(`{qt['cr']:.2f}×` vs. `{uni['cr']:.2f}×`), while **{lower_rmse}** produced the lower "
            f"reconstruction error (`{qt['rmse']:.2f}` vs. `{uni['rmse']:.2f}` RMSE). "
            "In practice, higher compression reduces file size at the cost of greater visual distortion, "
            "whereas lower RMSE preserves more original detail."
        )
