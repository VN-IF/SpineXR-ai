"""Tests for annotation parser and annotation normalization."""

import pandas as pd

from spinexr.data.annotation_parser import generate_yolo_labels, vindr_to_yolo
from spinexr.data.normalize import normalize_annotations


class TestVindrToYolo:
    def test_basic_conversion(self):
        row = pd.Series(
            {
                "lesion_type": "Osteophytes",
                "xmin": 100.0,
                "ymin": 200.0,
                "xmax": 200.0,
                "ymax": 400.0,
            }
        )
        result = vindr_to_yolo(row, img_width=1000, img_height=1000)
        # x_center = (100+200)/(2*1000) = 0.15
        # y_center = (200+400)/(2*1000) = 0.3
        # w = (200-100)/1000 = 0.1
        # h = (400-200)/1000 = 0.2
        assert result == "0 0.150000 0.300000 0.100000 0.200000"

    def test_no_finding_returns_none(self):
        row = pd.Series(
            {
                "lesion_type": "No finding",
                "xmin": None,
                "ymin": None,
                "xmax": None,
                "ymax": None,
            }
        )
        assert vindr_to_yolo(row, 512, 512) is None

    def test_nan_coords_returns_none(self):
        row = pd.Series(
            {
                "lesion_type": "Osteophytes",
                "xmin": float("nan"),
                "ymin": 100.0,
                "xmax": 200.0,
                "ymax": 300.0,
            }
        )
        assert vindr_to_yolo(row, 512, 512) is None

    def test_all_class_ids(self):
        from spinexr.constants import LESION_CLASSES

        for lesion_name, expected_id in LESION_CLASSES.items():
            row = pd.Series(
                {
                    "lesion_type": lesion_name,
                    "xmin": 10.0,
                    "ymin": 10.0,
                    "xmax": 50.0,
                    "ymax": 50.0,
                }
            )
            result = vindr_to_yolo(row, 100, 100)
            assert result is not None
            assert result.startswith(f"{expected_id} ")


class TestNormalize:
    def test_normalize_removes_rad_id(self, sample_annotations_csv):
        df = pd.read_csv(sample_annotations_csv)
        result = normalize_annotations(df)
        assert "rad_id" not in result.columns

    def test_no_finding_collapsed_to_one_row(self, sample_annotations_csv):
        df = pd.read_csv(sample_annotations_csv)
        result = normalize_annotations(df)
        # img002 has only No-finding rows (no lesions) -> one row in output
        img002 = result[result["image_id"] == "img002"]
        assert len(img002) == 1
        assert img002.iloc[0]["lesion_type"] == "No finding"

    def test_lesion_bboxes_deduplicated(self, sample_annotations_csv):
        df = pd.read_csv(sample_annotations_csv)
        result = normalize_annotations(df)
        # img001 has several lesion rows -> distinct bboxes should be kept
        img001_lesions = result[
            (result["image_id"] == "img001") & (result["lesion_type"] != "No finding")
        ]
        assert len(img001_lesions) >= 2  # At least the distinct bboxes


class TestGenerateYoloLabels:
    def test_creates_label_files(self, tmp_dir, sample_annotations_csv, sample_metadata_csv):
        annotations = pd.read_csv(sample_annotations_csv)
        normalized = normalize_annotations(annotations)
        metadata = pd.read_csv(sample_metadata_csv)

        output_dir = tmp_dir / "labels"
        stats = generate_yolo_labels(normalized, metadata, output_dir)

        assert stats["total"] > 0
        assert (output_dir / "img001.txt").exists()
        assert (output_dir / "img002.txt").exists()

    def test_no_finding_creates_empty_file(
        self, tmp_dir, sample_annotations_csv, sample_metadata_csv
    ):
        annotations = pd.read_csv(sample_annotations_csv)
        normalized = normalize_annotations(annotations)
        metadata = pd.read_csv(sample_metadata_csv)

        output_dir = tmp_dir / "labels"
        generate_yolo_labels(normalized, metadata, output_dir)

        # img002 is "No finding" -> empty label file
        content = (output_dir / "img002.txt").read_text()
        assert content.strip() == ""
