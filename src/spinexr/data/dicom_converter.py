"""Convert DICOM files to CLAHE-enhanced JPG images.

Handles:
- VOI LUT application (proper windowing for 12/16-bit DICOM)
- MONOCHROME1 inversion (dark bone on white -> white bone on dark)
- CLAHE contrast enhancement (makes osteophytes and disc narrowing visible)
- Aspect-ratio-preserving resize to target size
- Metadata extraction (original dimensions needed for YOLO label normalization)
"""

import csv
import os
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pydicom
from pydicom.pixels import apply_voi_lut
from tqdm import tqdm

from spinexr.constants import (
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID,
    DEFAULT_IMAGE_SIZE,
    JPEG_QUALITY,
    PROJECT_ROOT,
)


def _coerce_window_value(value: object) -> float | None:
    """Parse a DICOM Window Center/Width value to float, tolerating malformed strings.

    Some VinDr-SpineXR DICOMs store WindowCenter/WindowWidth as "32688," (string
    with trailing comma) instead of a DS/number. Return the first parseable
    number, or None if no numeric value can be extracted.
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
    """Rewrite malformed WindowCenter/WindowWidth so apply_voi_lut can parse them.

    Drops the tags entirely if they cannot be coerced to a finite positive
    width, which lets apply_voi_lut skip windowing instead of crashing.
    """
    wc = _coerce_window_value(ds.get("WindowCenter"))
    ww = _coerce_window_value(ds.get("WindowWidth"))

    # Width must be >= 1 for VOI LUT to be meaningful.
    if wc is None or ww is None or ww < 1:
        for tag in ("WindowCenter", "WindowWidth", "VOILUTFunction"):
            if tag in ds:
                del ds[tag]
        return

    ds.WindowCenter = wc
    ds.WindowWidth = ww


def read_dicom_as_array(dicom_path: Path) -> np.ndarray:
    """Read a DICOM file and return a normalized uint8 array.

    Steps:
    1. Apply VOI LUT for proper windowing (with sanitized window tags)
    2. Handle MONOCHROME1 (invert if needed)
    3. Normalize to [0, 255] uint8 using percentile clipping (robust to
       single-pixel outliers like cosmic-ray hits or metal saturation —
       relevant when VOI LUT was dropped by `_sanitize_voi_tags`)
    """
    ds = pydicom.dcmread(dicom_path)
    _sanitize_voi_tags(ds)
    pixel_array = apply_voi_lut(ds.pixel_array, ds).astype(np.float64)

    # MONOCHROME1: higher values = darker (inverted from standard display)
    if getattr(ds, "PhotometricInterpretation", "MONOCHROME2") == "MONOCHROME1":
        pixel_array = pixel_array.max() - pixel_array

    # Percentile clip discards the top/bottom 0.5% before linear scaling.
    # Wider than [1, 99] specifically so high-density surgical implants
    # (one of the 7 lesion classes) keep their bright detail — at [1, 99]
    # the implant pixels were systematically clipped into a single 8-bit
    # value, which collapsed the class signal at preprocessing time.
    pmin, pmax = np.percentile(pixel_array, [0.5, 99.5])
    if pmax > pmin:
        pixel_array = np.clip(pixel_array, pmin, pmax)
        pixel_array = (pixel_array - pmin) / (pmax - pmin) * 255.0
    else:
        pixel_array = np.zeros_like(pixel_array)

    return pixel_array.astype(np.uint8)


def apply_clahe(image: np.ndarray, clip_limit: float, tile_grid: tuple[int, int]) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(image)


def resize_longest_side(image: np.ndarray, target_size: int) -> np.ndarray:
    """Resize image so the longest side equals target_size, preserving aspect ratio."""
    h, w = image.shape[:2]
    if max(h, w) <= target_size:
        return image

    if h >= w:
        new_h = target_size
        new_w = int(w * target_size / h)
    else:
        new_w = target_size
        new_h = int(h * target_size / w)

    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def convert_single_dicom(
    dicom_path: Path,
    output_path: Path,
    target_size: int = DEFAULT_IMAGE_SIZE,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    tile_grid: tuple[int, int] = CLAHE_TILE_GRID,
    quality: int = JPEG_QUALITY,
) -> tuple[int, int, int, int]:
    """Convert a single DICOM to CLAHE-enhanced JPG.

    Returns:
        (orig_width, orig_height, new_width, new_height)
    """
    image = read_dicom_as_array(dicom_path)
    if image.size == 0 or image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("Empty pixel array after DICOM decode")
    orig_h, orig_w = image.shape[:2]

    # RESIZE BEFORE CLAHE. CLAHE's tile_grid (e.g. 8×8) is calibrated for
    # the working resolution. Applying CLAHE at the native ~2500 px DICOM
    # size gives ~310 px tiles, then downsampling 2.5× smears the per-tile
    # histogram boundaries and over-amplifies fine noise that masquerades
    # as osteophyte edges. Resizing first keeps tiles at ~128 px on the
    # 1024 px working image — the regime CLAHE was designed for.
    image = resize_longest_side(image, target_size)
    image = apply_clahe(image, clip_limit, tile_grid)
    new_h, new_w = image.shape[:2]
    if new_h == 0 or new_w == 0:
        raise ValueError("Zero-sized image after resize/CLAHE")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(output_path), image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Failed to write JPG")

    return orig_w, orig_h, new_w, new_h


def _convert_worker(
    dicom_path: Path,
    output_dir: Path,
    target_size: int,
) -> tuple[str, tuple[int, int, int, int] | None, str | None]:
    """Worker for multiprocessing. Returns (image_id, dims, error_message)."""
    image_id = dicom_path.stem
    output_path = output_dir / f"{image_id}.jpg"
    try:
        dims = convert_single_dicom(dicom_path, output_path, target_size)
        return image_id, dims, None
    except Exception as e:
        return image_id, None, str(e)


def convert_directory(
    input_dir: Path,
    output_dir: Path,
    metadata_path: Path,
    target_size: int = DEFAULT_IMAGE_SIZE,
    n_samples: int | None = None,
    workers: int | None = None,
) -> None:
    """Convert all DICOM files in a directory to JPG.

    Uses a process pool with order-preserving imap so the resulting JPG bytes
    and metadata CSV row order are bit-identical to a sequential run.

    Args:
        input_dir: Directory containing .dicom files.
        output_dir: Directory to save .jpg files.
        metadata_path: Path to save metadata CSV (image dimensions).
        target_size: Target size for longest side.
        n_samples: If set, only convert first N files (for prototyping).
        workers: Number of parallel processes. None = os.cpu_count(), 1 = sequential.
    """
    dicom_files = sorted(input_dir.glob("*.dicom"))
    if not dicom_files:
        print(f"No .dicom files found in {input_dir}")
        return

    if n_samples is not None:
        dicom_files = dicom_files[:n_samples]

    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    n_workers = workers if workers is not None else (os.cpu_count() or 1)
    n_workers = max(1, min(n_workers, len(dicom_files)))

    errors: list[tuple[str, str]] = []

    worker = partial(_convert_worker, output_dir=output_dir, target_size=target_size)
    chunksize = max(1, len(dicom_files) // (n_workers * 16))

    def _rel(path: Path) -> str:
        try:
            return str(path.resolve().relative_to(PROJECT_ROOT)).replace("\\", "/")
        except ValueError:
            return str(path)

    with open(metadata_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "image_id",
                "orig_width",
                "orig_height",
                "new_width",
                "new_height",
                "dicom_path",
                "jpg_path",
            ]
        )

        desc = f"Converting {input_dir.name} ({n_workers} workers)"
        if n_workers == 1:
            results_iter = (worker(p) for p in dicom_files)
        else:
            pool = Pool(processes=n_workers)
            results_iter = pool.imap(worker, dicom_files, chunksize=chunksize)

        path_index = {p.stem: p for p in dicom_files}

        try:
            for image_id, dims, error in tqdm(results_iter, total=len(dicom_files), desc=desc):
                if error is not None:
                    errors.append((image_id, error))
                else:
                    src_dicom = path_index[image_id]
                    dst_jpg = output_dir / f"{image_id}.jpg"
                    writer.writerow([image_id, *dims, _rel(src_dicom), _rel(dst_jpg)])
        finally:
            if n_workers > 1:
                pool.close()
                pool.join()

    # Persist a structured error log so silent failures stop being silent.
    error_log_path = metadata_path.with_stem(metadata_path.stem + "_errors")
    if errors:
        with open(error_log_path, "w", newline="") as f:
            err_writer = csv.writer(f)
            err_writer.writerow(["image_id", "dicom_path", "error"])
            for image_id, err in errors:
                src = path_index.get(image_id)
                err_writer.writerow([image_id, _rel(src) if src else "", err])
        print(f"\n⚠ {len(errors)} errors during conversion (full log: {_rel(error_log_path)}):")
        for image_id, err in errors[:10]:
            print(f"  {image_id}: {err}")
        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more")
    else:
        # Wipe a stale error log from a prior run so the absence of errors is visible.
        if error_log_path.exists():
            error_log_path.unlink()
        print(f"✓ All {len(dicom_files)} files converted successfully")
