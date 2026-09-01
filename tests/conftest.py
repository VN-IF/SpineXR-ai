"""Shared test fixtures for SpineXR tests."""

import csv
import tempfile
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def tmp_dir():
    """Provide a temporary directory for test outputs."""
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture
def sample_image():
    """Create a simple grayscale test image (uint8)."""
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, size=(512, 384), dtype=np.uint8)


@pytest.fixture
def sample_annotations_csv(tmp_dir):
    """Create a minimal VinDr-style annotations CSV for testing."""
    csv_path = tmp_dir / "annotations.csv"
    rows = [
        [
            "study_id",
            "series_id",
            "image_id",
            "rad_id",
            "lesion_type",
            "xmin",
            "ymin",
            "xmax",
            "ymax",
        ],
        ["study1", "series1", "img001", "rad1", "Osteophytes", "100.0", "200.0", "150.0", "280.0"],
        ["study1", "series1", "img001", "rad1", "Osteophytes", "300.0", "400.0", "350.0", "450.0"],
        ["study1", "series1", "img001", "rad2", "Osteophytes", "102.0", "198.0", "148.0", "282.0"],
        ["study1", "series1", "img002", "rad1", "No finding", "", "", "", ""],
        ["study1", "series1", "img002", "rad2", "No finding", "", "", "", ""],
        ["study1", "series1", "img002", "rad3", "No finding", "", "", "", ""],
        [
            "study2",
            "series2",
            "img003",
            "rad1",
            "Vertebral collapse",
            "50.0",
            "100.0",
            "200.0",
            "300.0",
        ],
        [
            "study2",
            "series2",
            "img003",
            "rad2",
            "Vertebral collapse",
            "55.0",
            "95.0",
            "195.0",
            "305.0",
        ],
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)
    return csv_path


@pytest.fixture
def sample_metadata_csv(tmp_dir):
    """Create a minimal metadata CSV for testing."""
    csv_path = tmp_dir / "metadata.csv"
    rows = [
        ["image_id", "orig_width", "orig_height", "new_width", "new_height"],
        ["img001", "512", "512", "512", "512"],
        ["img002", "384", "512", "384", "512"],
        ["img003", "1024", "1024", "1024", "1024"],
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)
    return csv_path
