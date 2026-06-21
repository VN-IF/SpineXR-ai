"""Tests for the Modal inference preprocessing pipeline (AI-09).

Covers the bytes-based decoders specific to the Modal endpoint
(`dicom_bytes_to_array`, `image_bytes_to_array`) and the `preprocess_for_yolo`
dispatcher. The underlying VOI LUT / MONOCHROME1 / percentile / CLAHE /
resize logic is exercised in test_dicom_converter; we don't re-test that
here — only the new bytes interface and the dispatcher routing.
"""

import io

import numpy as np
import pydicom
import pytest
from PIL import Image, UnidentifiedImageError
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.errors import InvalidDicomError
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from modal_app.preprocessing import (
    IMAGE_SIZE,
    dicom_bytes_to_array,
    image_bytes_to_array,
    preprocess_for_yolo,
)


def _make_dicom_bytes(
    width: int = 64,
    height: int = 64,
    photometric: str = "MONOCHROME2",
    pixel_fill: int | None = None,
    seed: int = 42,
) -> bytes:
    """Build a minimal DICOM in memory and return its serialized bytes."""
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = pydicom.uid.UID("1.2.840.10008.5.1.4.1.1.7")
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = file_meta
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.Modality = "DX"
    ds.Rows = height
    ds.Columns = width
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = photometric

    if pixel_fill is not None:
        pixel = np.full((height, width), pixel_fill, dtype=np.uint8)
    else:
        rng = np.random.default_rng(seed)
        pixel = rng.integers(0, 256, size=(height, width), dtype=np.uint8)
    ds.PixelData = pixel.tobytes()

    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


def _make_png_bytes(image: np.ndarray, fmt: str = "PNG") -> bytes:
    """Encode a numpy image as PNG/JPEG bytes."""
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format=fmt)
    return buf.getvalue()


def _make_monochrome1_dicom_bytes(size: int = 32) -> bytes:
    """Two-region MONOCHROME1 DICOM: low-value top, high-value bottom.

    Conversion should invert these so the top half ends up *brighter* in
    the uint8 output than the bottom half. Used to verify the inversion
    branch fires for the ~9.4 % of VinDr files that are MONOCHROME1.
    """
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = pydicom.uid.UID("1.2.840.10008.5.1.4.1.1.7")
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = file_meta
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.Modality = "DX"
    ds.Rows = ds.Columns = size
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME1"

    pixel = np.zeros((size, size), dtype=np.uint8)
    pixel[: size // 2] = 50  # low value -> displays bright -> ends up bright
    pixel[size // 2 :] = 200  # high value -> displays dark -> ends up dark
    ds.PixelData = pixel.tobytes()

    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


class TestImageBytesToArray:
    def test_png_grayscale_roundtrip(self):
        rng = np.random.default_rng(0)
        original = rng.integers(0, 256, size=(100, 80), dtype=np.uint8)
        png_bytes = _make_png_bytes(original, fmt="PNG")

        result = image_bytes_to_array(png_bytes)

        assert result.dtype == np.uint8
        assert result.shape == original.shape
        # PNG is lossless for grayscale uint8 — round-trip must be exact.
        np.testing.assert_array_equal(result, original)

    def test_jpeg_grayscale_decodes_to_uint8(self):
        rng = np.random.default_rng(1)
        original = rng.integers(0, 256, size=(64, 48), dtype=np.uint8)
        jpg_bytes = _make_png_bytes(original, fmt="JPEG")

        result = image_bytes_to_array(jpg_bytes)

        assert result.dtype == np.uint8
        assert result.shape == original.shape

    def test_rgb_png_collapses_to_single_channel(self):
        # Upstream might upload a colourized X-ray scan; YOLO expects 1 channel.
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        rgb[..., 0] = 200  # red
        png_bytes = _make_png_bytes(rgb, fmt="PNG")

        result = image_bytes_to_array(png_bytes)

        assert result.ndim == 2, "RGB inputs must be converted to single-channel"
        assert result.dtype == np.uint8

    def test_rejects_invalid_bytes(self):
        with pytest.raises(UnidentifiedImageError):
            image_bytes_to_array(b"not a real image")


class TestDicomBytesToArray:
    def test_basic_roundtrip_returns_uint8_with_expected_shape(self):
        data = _make_dicom_bytes(width=64, height=80, seed=7)
        result = dicom_bytes_to_array(data)
        assert result.dtype == np.uint8
        assert result.shape == (80, 64)  # (rows, cols)

    def test_monochrome1_is_inverted(self):
        # PhotometricInterpretation=MONOCHROME1 means "low values render bright."
        # Converter inverts so the bright-intent (low-value) top half ends up
        # high in the uint8 array, dark-intent (high-value) bottom half low.
        data = _make_monochrome1_dicom_bytes(size=32)

        result = dicom_bytes_to_array(data)
        top = result[:16].mean()
        bottom = result[16:].mean()
        assert top > bottom, (
            f"MONOCHROME1 inversion did not fire: top={top:.0f}, bottom={bottom:.0f}"
        )

    def test_rejects_invalid_bytes(self):
        with pytest.raises(InvalidDicomError):
            dicom_bytes_to_array(b"definitely not a dicom")


class TestPreprocessForYolo:
    def test_dispatches_to_dicom_decoder_when_is_dicom_true(self):
        data = _make_dicom_bytes(width=128, height=96)
        arr, orig_h, orig_w = preprocess_for_yolo(data, is_dicom=True)
        # If routing was wrong (tried to decode DICOM bytes as PNG) Pillow
        # would have raised UnidentifiedImageError — reaching this assert
        # already proves the dispatch.
        assert arr.dtype == np.uint8
        assert arr.ndim == 3  # YOLO needs 3-channel input: grayscale replicated to RGB
        assert arr.shape[2] == 3
        assert (orig_h, orig_w) == (96, 128)

    def test_dispatches_to_image_decoder_when_is_dicom_false(self):
        original = np.full((128, 96), 128, dtype=np.uint8)
        data = _make_png_bytes(original, fmt="PNG")
        arr, orig_h, orig_w = preprocess_for_yolo(data, is_dicom=False)
        assert arr.dtype == np.uint8
        assert arr.ndim == 3  # YOLO needs 3-channel input: grayscale replicated to RGB
        assert arr.shape[2] == 3
        assert (orig_h, orig_w) == (128, 96)

    def test_large_image_is_resized_to_at_most_image_size(self):
        # 2048 → must be downsized to IMAGE_SIZE (1024) on the longest side,
        # but the returned (orig_h, orig_w) must reflect the PRE-resize size
        # so the postprocess step can rescale bboxes correctly.
        rng = np.random.default_rng(0)
        big = rng.integers(0, 256, size=(2048, 1024), dtype=np.uint8)
        data = _make_png_bytes(big, fmt="PNG")
        arr, orig_h, orig_w = preprocess_for_yolo(data, is_dicom=False)
        # Aspect ratio preserved (2:1) → 1024 × 512, plus the 3 replicated RGB channels.
        assert arr.shape == (IMAGE_SIZE, IMAGE_SIZE // 2, 3)
        assert max(arr.shape[:2]) == IMAGE_SIZE
        # Original dimensions surface unchanged.
        assert (orig_h, orig_w) == (2048, 1024)

    def test_small_image_is_not_upscaled(self):
        # Smaller than IMAGE_SIZE → resize_longest_side leaves it alone; the
        # processed array matches the original dimensions.
        original = np.full((256, 256), 100, dtype=np.uint8)
        data = _make_png_bytes(original, fmt="PNG")
        arr, orig_h, orig_w = preprocess_for_yolo(data, is_dicom=False)
        assert arr.shape == (256, 256, 3)
        assert (orig_h, orig_w) == (256, 256)

    def test_dicom_extension_routing_via_real_pipeline(self):
        # End-to-end: build DICOM + PNG bytes of the same logical image,
        # both must come out as valid uint8 arrays through their respective
        # decoders. Catches accidental swap of the `is_dicom` flag.
        dicom_bytes = _make_dicom_bytes(width=128, height=128, seed=5)
        png = np.full((128, 128), 100, dtype=np.uint8)
        png_bytes = _make_png_bytes(png, fmt="PNG")

        d_arr, _, _ = preprocess_for_yolo(dicom_bytes, is_dicom=True)
        p_arr, _, _ = preprocess_for_yolo(png_bytes, is_dicom=False)

        assert d_arr.dtype == np.uint8
        assert p_arr.dtype == np.uint8
