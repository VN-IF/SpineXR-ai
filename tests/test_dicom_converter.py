"""Tests for DICOM converter functions."""

import csv

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from spinexr.data.dicom_converter import (
    apply_clahe,
    convert_directory,
    read_dicom_as_array,
    resize_longest_side,
)


def _write_test_dicom(path, width=64, height=64, seed=42):
    """Write a minimal valid DICOM at `path` for use as test input."""
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = pydicom.uid.UID("1.2.840.10008.5.1.4.1.1.7")
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = file_meta
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.PatientID = "test"
    ds.Modality = "DX"
    ds.Rows = height
    ds.Columns = width
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"

    rng = np.random.default_rng(seed)
    ds.PixelData = rng.integers(0, 256, size=(height, width), dtype=np.uint8).tobytes()

    ds.save_as(str(path), enforce_file_format=True)


def _write_outlier_dicom(path, size=64, normal_low=50, normal_high=100, outlier=4095, seed=42):
    """DICOM with mostly-uniform pixels + one saturated outlier, no VOI tags.

    With raw min/max normalization the outlier pulls pmax to 4095 and the
    50–100 range is crushed into ~3 8-bit codes. With percentile clipping,
    the outlier is discarded and the normal range spans most of [0, 255].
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
    ds.Rows = size
    ds.Columns = size
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    # Deliberately omit WindowCenter/Width so apply_voi_lut returns raw pixels.

    rng = np.random.default_rng(seed)
    pixel = rng.integers(normal_low, normal_high + 1, size=(size, size), dtype=np.uint16)
    pixel[0, 0] = outlier
    ds.PixelData = pixel.tobytes()

    ds.save_as(str(path), enforce_file_format=True)


def _write_monochrome1_dicom(path, size=64, bright_intent=100, dark_intent=4000):
    """DICOM with PhotometricInterpretation=MONOCHROME1 and a 2-region pattern.

    In MONOCHROME1, low pixel values are intended to be displayed as BRIGHT.
    Our converter inverts via `pixel.max() - pixel` before normalization, so
    the bright-intent half should end up high in the uint8 output, and the
    dark-intent half low. 988 / 10,466 (9.4%) of VinDr files take this path.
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
    ds.Rows = size
    ds.Columns = size
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME1"  # triggers inversion

    pixel = np.zeros((size, size), dtype=np.uint16)
    pixel[: size // 2, :] = bright_intent  # low value -> bright on display
    pixel[size // 2 :, :] = dark_intent  # high value -> dark on display
    ds.PixelData = pixel.tobytes()

    ds.save_as(str(path), enforce_file_format=True)


class TestMonochrome1Inversion:
    def test_bright_intent_pixels_end_up_bright(self, tmp_dir):
        # 9.4% of VinDr files are MONOCHROME1; without the inversion the bone
        # would render on a bright background and the model would silently
        # train on negatives of those images. This test pins down the path.
        path = tmp_dir / "mono1.dicom"
        _write_monochrome1_dicom(path)
        img = read_dicom_as_array(path)

        size = img.shape[0]
        top_mean = img[: size // 2].mean()  # was bright-intent (pixel value 100)
        bottom_mean = img[size // 2 :].mean()  # was dark-intent (pixel value 4000)

        assert (
            top_mean > bottom_mean
        ), f"MONOCHROME1 inversion did not fire: top={top_mean:.0f}, bottom={bottom_mean:.0f}"
        # Tighter check: bright-intent half should saturate near white, dark near black.
        assert top_mean >= 200, f"Bright-intent not bright enough: {top_mean:.0f}"
        assert bottom_mean <= 50, f"Dark-intent not dark enough: {bottom_mean:.0f}"


class TestPercentileNormalization:
    def test_single_outlier_does_not_crush_normal_range(self, tmp_dir):
        path = tmp_dir / "outlier.dicom"
        _write_outlier_dicom(path, normal_low=50, normal_high=100, outlier=4095)

        img = read_dicom_as_array(path)

        # Mask the outlier corner; everything else is the "normal" tissue range.
        body = img.copy()
        body[0, 0] = 0
        normal = body[1:].ravel()  # exclude the row containing the outlier mask

        # With raw min/max, pixel value 75 maps to (75 - 50) / (4095 - 50) * 255 ≈ 1.6
        # → median would land near 0. Percentile clip lifts it well above that.
        median = float(np.median(normal))
        assert median > 100, (
            f"Normal range was crushed by the outlier: median={median:.1f} "
            "(expected > 100 with percentile clipping)"
        )

    def test_uniform_image_does_not_crash(self, tmp_dir):
        # All pixels equal → pmin == pmax; the function returns zeros, not NaN.
        path = tmp_dir / "uniform.dicom"
        _write_outlier_dicom(path, normal_low=128, normal_high=128, outlier=128)

        img = read_dicom_as_array(path)

        assert img.dtype == np.uint8
        assert (img == 0).all(), "Uniform input should produce a zero array"


class TestCLAHE:
    def test_output_shape_matches_input(self, sample_image):
        result = apply_clahe(sample_image, clip_limit=2.0, tile_grid=(8, 8))
        assert result.shape == sample_image.shape

    def test_output_dtype_is_uint8(self, sample_image):
        result = apply_clahe(sample_image, clip_limit=2.0, tile_grid=(8, 8))
        assert result.dtype == np.uint8

    def test_output_range(self, sample_image):
        result = apply_clahe(sample_image, clip_limit=2.0, tile_grid=(8, 8))
        assert result.min() >= 0
        assert result.max() <= 255


class TestResizeLongestSide:
    def test_tall_image(self):
        image = np.zeros((1000, 500), dtype=np.uint8)
        resized = resize_longest_side(image, 512)
        assert resized.shape[0] == 512  # height is longest
        assert resized.shape[1] == 256  # proportional

    def test_wide_image(self):
        image = np.zeros((500, 1000), dtype=np.uint8)
        resized = resize_longest_side(image, 512)
        assert resized.shape[1] == 512  # width is longest
        assert resized.shape[0] == 256

    def test_small_image_unchanged(self):
        image = np.zeros((256, 256), dtype=np.uint8)
        resized = resize_longest_side(image, 512)
        assert resized.shape == (256, 256)  # no resize needed

    def test_square_image(self):
        image = np.zeros((1000, 1000), dtype=np.uint8)
        resized = resize_longest_side(image, 512)
        assert resized.shape == (512, 512)


class TestConvertDirectory:
    def _setup(self, tmp_dir, n_good=2, n_corrupt=0):
        input_dir = tmp_dir / "input"
        output_dir = tmp_dir / "output"
        input_dir.mkdir()
        for i in range(n_good):
            _write_test_dicom(input_dir / f"good{i:03d}.dicom", seed=i)
        for i in range(n_corrupt):
            (input_dir / f"bad{i:03d}.dicom").write_bytes(b"not a dicom file")
        metadata_path = tmp_dir / "metadata.csv"
        return input_dir, output_dir, metadata_path

    def test_metadata_includes_path_columns(self, tmp_dir):
        input_dir, output_dir, metadata_path = self._setup(tmp_dir, n_good=2)
        convert_directory(input_dir, output_dir, metadata_path, target_size=64, workers=1)

        with open(metadata_path) as f:
            rows = list(csv.reader(f))
        assert rows[0] == [
            "image_id",
            "orig_width",
            "orig_height",
            "new_width",
            "new_height",
            "dicom_path",
            "jpg_path",
        ]
        assert len(rows) == 1 + 2  # header + 2 successful conversions
        for row in rows[1:]:
            assert row[5]  # dicom_path non-empty
            assert row[6].endswith(".jpg")

    def test_writes_error_log_with_schema(self, tmp_dir):
        input_dir, output_dir, metadata_path = self._setup(tmp_dir, n_good=1, n_corrupt=1)
        convert_directory(input_dir, output_dir, metadata_path, target_size=64, workers=1)

        error_log = tmp_dir / "metadata_errors.csv"
        assert error_log.exists(), "Error log should be written when a conversion fails"

        with open(error_log) as f:
            rows = list(csv.reader(f))
        assert rows[0] == ["image_id", "dicom_path", "error"]
        bad_rows = [r for r in rows[1:] if r[0] == "bad000"]
        assert len(bad_rows) == 1
        assert bad_rows[0][2]  # non-empty error message

    def test_clean_rerun_removes_stale_error_log(self, tmp_dir):
        input_dir, output_dir, metadata_path = self._setup(tmp_dir, n_good=1)
        stale_log = tmp_dir / "metadata_errors.csv"
        stale_log.write_text("image_id,dicom_path,error\nold,old/path.dicom,old error\n")
        assert stale_log.exists()

        convert_directory(input_dir, output_dir, metadata_path, target_size=64, workers=1)

        assert not stale_log.exists(), "Stale error log should be deleted on a clean run"
