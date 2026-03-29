"""Tests for DICOM converter functions."""

import numpy as np
import pytest

from spinexr.data.dicom_converter import apply_clahe, resize_longest_side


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
