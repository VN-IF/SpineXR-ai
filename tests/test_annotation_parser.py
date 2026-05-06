"""Tests for annotation parser and annotation normalization."""

import csv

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
        line, error = vindr_to_yolo(row, img_width=1000, img_height=1000)
        # x_center = (100+200)/(2*1000) = 0.15
        # y_center = (200+400)/(2*1000) = 0.3
        # w = (200-100)/1000 = 0.1
        # h = (400-200)/1000 = 0.2
        assert line == "0 0.150000 0.300000 0.100000 0.200000"
        assert error is None

    def test_no_finding_is_silent_skip(self):
        row = pd.Series(
            {
                "lesion_type": "No finding",
                "xmin": None,
                "ymin": None,
                "xmax": None,
                "ymax": None,
            }
        )
        # No finding rows have no bbox to emit; this is expected, not an error.
        assert vindr_to_yolo(row, 512, 512) == (None, None)

    def test_nan_coords_returns_error(self):
        row = pd.Series(
            {
                "lesion_type": "Osteophytes",
                "xmin": float("nan"),
                "ymin": 100.0,
                "xmax": 200.0,
                "ymax": 300.0,
            }
        )
        line, error = vindr_to_yolo(row, 512, 512)
        assert line is None
        assert error is not None and "NaN" in error

    def test_inverted_bbox_returns_error(self):
        row = pd.Series(
            {
                "lesion_type": "Osteophytes",
                "xmin": 200.0,
                "ymin": 100.0,
                "xmax": 100.0,  # xmax < xmin
                "ymax": 300.0,
            }
        )
        line, error = vindr_to_yolo(row, 512, 512)
        assert line is None
        assert error is not None and "degenerate" in error.lower()

    def test_unknown_class_returns_error(self):
        row = pd.Series(
            {
                "lesion_type": "Made-up disease",
                "xmin": 10.0,
                "ymin": 10.0,
                "xmax": 50.0,
                "ymax": 50.0,
            }
        )
        line, error = vindr_to_yolo(row, 100, 100)
        assert line is None
        assert error is not None and "unknown" in error.lower()

    def test_subpixel_filter_drops_box_below_threshold(self):
        # 5 px shorter side, scale 0.5 -> 2.5 px after resize, below 4 px floor.
        # Filter is opt-in (default 0); pass min_resized_px=4 explicitly.
        row = pd.Series(
            {
                "lesion_type": "Osteophytes",
                "xmin": 100.0,
                "ymin": 100.0,
                "xmax": 105.0,
                "ymax": 200.0,
            }
        )
        line, error = vindr_to_yolo(row, 1000, 1000, resize_scale=0.5, min_resized_px=4.0)
        assert line is None
        assert error is not None and error.startswith("filter:")

    def test_subpixel_filter_disabled_with_zero_threshold(self):
        # Same tiny box, but min_resized_px=0 disables the filter.
        row = pd.Series(
            {
                "lesion_type": "Osteophytes",
                "xmin": 100.0,
                "ymin": 100.0,
                "xmax": 105.0,
                "ymax": 200.0,
            }
        )
        line, error = vindr_to_yolo(row, 1000, 1000, resize_scale=0.5, min_resized_px=0.0)
        assert line is not None
        assert error is None

    def test_subpixel_filter_keeps_box_above_threshold(self):
        # 20 px shorter side at scale 0.5 -> 10 px, well above the 4 px floor.
        row = pd.Series(
            {
                "lesion_type": "Osteophytes",
                "xmin": 100.0,
                "ymin": 100.0,
                "xmax": 200.0,
                "ymax": 120.0,
            }
        )
        line, error = vindr_to_yolo(row, 1000, 1000, resize_scale=0.5, min_resized_px=4.0)
        assert line is not None
        assert error is None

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
            line, error = vindr_to_yolo(row, 100, 100)
            assert error is None
            assert line is not None
            assert line.startswith(f"{expected_id} ")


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


class TestErrorLog:
    def _metadata_for(self, image_ids: list[str]) -> pd.DataFrame:
        return pd.DataFrame(
            [{"image_id": i, "orig_width": 1000, "orig_height": 1000} for i in image_ids]
        )

    def test_persists_invalid_bbox_log(self, tmp_dir):
        # 1 valid bbox + 1 NaN-coordinate bbox + 1 inverted bbox.
        annotations = pd.DataFrame(
            [
                {  # valid
                    "image_id": "img001",
                    "lesion_type": "Osteophytes",
                    "xmin": 100.0,
                    "ymin": 100.0,
                    "xmax": 200.0,
                    "ymax": 200.0,
                },
                {  # NaN -> error
                    "image_id": "img001",
                    "lesion_type": "Osteophytes",
                    "xmin": float("nan"),
                    "ymin": 50.0,
                    "xmax": 80.0,
                    "ymax": 90.0,
                },
                {  # inverted -> error
                    "image_id": "img002",
                    "lesion_type": "Osteophytes",
                    "xmin": 300.0,
                    "ymin": 100.0,
                    "xmax": 200.0,
                    "ymax": 200.0,
                },
            ]
        )
        metadata = self._metadata_for(["img001", "img002"])
        errors_path = tmp_dir / "labels_errors.csv"
        stats = generate_yolo_labels(
            annotations, metadata, tmp_dir / "labels", errors_path=errors_path
        )

        assert stats["errors"] == 2
        assert errors_path.exists()
        with open(errors_path) as f:
            rows = list(csv.reader(f))
        assert rows[0] == ["image_id", "lesion_type", "reason"]
        assert len(rows) == 1 + 2  # header + 2 error rows
        # Each error row has a non-empty reason.
        for row in rows[1:]:
            assert row[2]

    def test_filtered_subpixel_does_not_count_as_error(self, tmp_dir):
        # 1 valid bbox + 1 sub-pixel bbox (5x100 px at scale 0.5 -> 2.5 px shorter side).
        annotations = pd.DataFrame(
            [
                {
                    "image_id": "img001",
                    "lesion_type": "Osteophytes",
                    "xmin": 100.0,
                    "ymin": 100.0,
                    "xmax": 200.0,
                    "ymax": 200.0,
                },
                {
                    "image_id": "img001",
                    "lesion_type": "Osteophytes",
                    "xmin": 50.0,
                    "ymin": 50.0,
                    "xmax": 55.0,
                    "ymax": 150.0,
                },
            ]
        )
        # orig 2000, new 1000 -> scale 0.5
        metadata = pd.DataFrame(
            [
                {
                    "image_id": "img001",
                    "orig_width": 2000,
                    "orig_height": 2000,
                    "new_width": 1000,
                    "new_height": 1000,
                }
            ]
        )
        errors_path = tmp_dir / "labels_errors.csv"
        stats = generate_yolo_labels(
            annotations,
            metadata,
            tmp_dir / "labels",
            errors_path=errors_path,
            min_resized_px=4.0,
        )

        assert stats["errors"] == 0
        assert stats["filtered_subpixel"] == 1
        assert not errors_path.exists(), "Sub-pixel filter is not an error — no log expected"
        # The valid bbox still made it into the label file.
        assert (tmp_dir / "labels" / "img001.txt").read_text().strip() != ""

    def test_clean_run_removes_stale_log(self, tmp_dir):
        annotations = pd.DataFrame(
            [
                {
                    "image_id": "img001",
                    "lesion_type": "Osteophytes",
                    "xmin": 100.0,
                    "ymin": 100.0,
                    "xmax": 200.0,
                    "ymax": 200.0,
                },
            ]
        )
        metadata = self._metadata_for(["img001"])
        errors_path = tmp_dir / "labels_errors.csv"
        # Plant a stale log from a hypothetical earlier run.
        errors_path.write_text("image_id,lesion_type,reason\nold,Osteophytes,stale error\n")
        assert errors_path.exists()

        stats = generate_yolo_labels(
            annotations, metadata, tmp_dir / "labels", errors_path=errors_path
        )

        assert stats["errors"] == 0
        assert not errors_path.exists(), "Stale errors log should be deleted on a clean run"
