"""Image preprocessing helpers for the SpineXR Modal inference endpoint.

Mirrors the AI-03 training pipeline (spinexr.data.dicom_converter) but
operates on raw bytes — split off so unit tests don't need to import
`modal` or build the container image.

The order resize-before-CLAHE is deliberate: CLAHE's tile grid is
calibrated for the working resolution (~128 px tiles at 1024-side
images). Running CLAHE at native ~2500 px before resize would smear
histogram boundaries and amplify fine noise.
"""

import io

import cv2
import numpy as np
import pydicom
from PIL import Image
from pydicom.pixels import apply_voi_lut

IMAGE_SIZE = 1024
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)


def _coerce_window_value(value):
    """Parse a DICOM Window Center/Width to float, tolerating malformed values.

    Some VinDr-SpineXR DICOMs store these as `"32688,"` strings (trailing
    comma); pydicom's apply_voi_lut crashes on those. Return the first
    parseable number, else None.
    """
    if value is None:
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, pydicom.multival.MultiValue):
        for item in value:
            coerced = _coerce_window_value(item)
            if coerced is not None:
                return coerced
        return None
    if isinstance(value, str):
        for token in value.split(","):
            token = token.strip()
            if not token:
                continue
            try:
                return float(token)
            except ValueError:
                continue
    return None


def _sanitize_voi_tags(ds: pydicom.Dataset) -> None:
    """Drop or rewrite malformed WindowCenter/WindowWidth before apply_voi_lut."""
    wc = _coerce_window_value(ds.get("WindowCenter"))
    ww = _coerce_window_value(ds.get("WindowWidth"))
    if wc is None or ww is None or ww < 1:
        for tag in ("WindowCenter", "WindowWidth", "VOILUTFunction"):
            if tag in ds:
                del ds[tag]
        return
    ds.WindowCenter = wc
    ds.WindowWidth = ww


def dicom_bytes_to_array(image_bytes: bytes) -> np.ndarray:
    """Decode DICOM bytes -> uint8 grayscale array using AI-03 windowing.

    Steps:
      1. VOI LUT (proper 12/16-bit windowing) with sanitized window tags.
      2. MONOCHROME1 inversion if needed (so bone reads bright).
      3. Percentile clip at [0.5, 99.5] before linear scaling to 8-bit —
         wider than [1, 99] so high-density surgical-implant pixels keep
         their bright detail (one of the 7 lesion classes).
    """
    ds = pydicom.dcmread(io.BytesIO(image_bytes))
    _sanitize_voi_tags(ds)
    pixel_array = apply_voi_lut(ds.pixel_array, ds).astype(np.float64)

    if getattr(ds, "PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1":
        pixel_array = pixel_array.max() - pixel_array

    pmin, pmax = np.percentile(pixel_array, [0.5, 99.5])
    if pmax > pmin:
        pixel_array = np.clip(pixel_array, pmin, pmax)
        pixel_array = (pixel_array - pmin) / (pmax - pmin) * 255.0
    else:
        pixel_array = np.zeros_like(pixel_array)
    return pixel_array.astype(np.uint8)


def image_bytes_to_array(image_bytes: bytes) -> np.ndarray:
    """Decode PNG/JPG bytes -> uint8 grayscale array (via Pillow)."""
    return np.array(Image.open(io.BytesIO(image_bytes)).convert("L"))


def resize_longest_side(image: np.ndarray, target_size: int = IMAGE_SIZE) -> np.ndarray:
    """Resize so the longest side equals target_size, preserving aspect ratio."""
    h, w = image.shape[:2]
    if max(h, w) <= target_size:
        return image
    if h >= w:
        new_h, new_w = target_size, int(w * target_size / h)
    else:
        new_w, new_h = target_size, int(h * target_size / w)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    tile_grid: tuple[int, int] = CLAHE_TILE_GRID,
) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalization (AI-03 settings)."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(image)


def preprocess_for_yolo(
    image_bytes: bytes, is_dicom: bool
) -> tuple[np.ndarray, int, int]:
    """End-to-end preprocessing matching AI-03's `convert_single_dicom` order.

    Returns:
        (processed_array, original_height, original_width).

    Original dimensions are captured BEFORE resize so the postprocess step
    can rescale YOLO bboxes (which live in the resized coordinate space)
    back to the user's original upload coordinates.
    """
    decoder = dicom_bytes_to_array if is_dicom else image_bytes_to_array
    arr = decoder(image_bytes)
    orig_h, orig_w = arr.shape[:2]
    arr = resize_longest_side(arr, target_size=IMAGE_SIZE)
    arr = apply_clahe(arr, clip_limit=CLAHE_CLIP_LIMIT, tile_grid=CLAHE_TILE_GRID)
    # YOLO expects 3-channel input; replicate grayscale across RGB channels.
    arr = np.stack([arr, arr, arr], axis=-1)
    return arr, orig_h, orig_w
