"""Input validation helpers for uploaded media, Threshold, and K."""

import os

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv"}
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB


def validate_upload(uploaded_file):
    """Validate an uploaded Streamlit file and return (media_type, extension).
    media_type is 'image' or 'video'. Raises ValueError on invalid input.
    """
    if uploaded_file is None:
        raise ValueError("Please upload an image or video file.")

    size = getattr(uploaded_file, "size", None)
    if size is not None:
        if size == 0:
            raise ValueError("The uploaded file is empty (0 bytes).")
        if size > MAX_UPLOAD_BYTES:
            mb = MAX_UPLOAD_BYTES / (1024 * 1024)
            raise ValueError(f"File is too large. Maximum allowed upload size is {mb:.0f} MB.")

    name = getattr(uploaded_file, "name", "") or ""
    ext = os.path.splitext(name)[1].lower()
    if ext in IMAGE_EXTENSIONS:
        return "image", ext
    if ext in VIDEO_EXTENSIONS:
        return "video", ext

    supported = ", ".join(sorted(IMAGE_EXTENSIONS | VIDEO_EXTENSIONS))
    raise ValueError(f"Unsupported file format '{ext or 'unknown'}'. Supported formats: {supported}")


def validate_threshold(raw_value):
    """Validate manual Threshold input (integer in 0..255). Returns int or raises ValueError."""
    if raw_value is None or str(raw_value).strip() == "":
        raise ValueError("Threshold cannot be empty. Enter an integer between 0 and 255.")
    text = str(raw_value).strip()
    try:
        val_float = float(text)
    except ValueError as exc:
        raise ValueError("Threshold must be a valid integer between 0 and 255.") from exc
    if not val_float.is_integer():
        raise ValueError("Threshold must be a whole integer (no decimals) between 0 and 255.")
    val = int(val_float)
    if not (0 <= val <= 255):
        raise ValueError("Threshold must be between 0 and 255 (inclusive).")
    return val


def validate_k(k_value):
    """Validate Uniform Quantizer K selection (integer in 1..7)."""
    if k_value not in {1, 2, 3, 4, 5, 6, 7}:
        raise ValueError("K must be an integer between 1 and 7.")
    return int(k_value)
