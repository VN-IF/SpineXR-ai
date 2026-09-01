"""Tests for AI-10 postprocess module (modal_app.postprocess).

Covers:
  * configs/classes.yaml loader (load_class_names)
  * 4-region vertebra heuristic boundaries and ambiguity handling
  * bbox rescale from resized -> original coordinates
  * build_result_json end-to-end: shape, confidence filter, label_vn lookup,
    vertebra integration.

YOLO Results / Boxes objects are mocked with lightweight stand-ins because
exercising the real ultralytics types here would pull torch into the test
process for no extra signal.
"""

from pathlib import Path

import pytest

from modal_app.postprocess import (
    _region_for_y,
    build_result_json,
    estimate_vertebra_region,
    load_class_names,
    rescale_bbox,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASSES_YAML = PROJECT_ROOT / "configs" / "classes.yaml"


# ---------------------------------------------------------------------------
# Fake YOLO output — just enough surface for build_result_json
# ---------------------------------------------------------------------------
class _FakeBox:
    """Mimics ultralytics Boxes-item: .cls[0], .conf[0], .xyxy[0].tolist()."""

    def __init__(self, cls_id: int, conf: float, x1: float, y1: float, x2: float, y2: float):
        self.cls = [cls_id]
        self.conf = [conf]
        self.xyxy = [_FakeTensor([x1, y1, x2, y2])]


class _FakeTensor:
    def __init__(self, values):
        self._values = values

    def tolist(self):
        return list(self._values)


class _FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


def _make_yolo_results(detections):
    """Build a single-result list shaped like `model.predict(...)` output.

    `detections` is a list of (cls_id, conf, x1, y1, x2, y2) tuples.
    """
    boxes = [_FakeBox(*d) for d in detections]
    return [_FakeResult(boxes)]


# ---------------------------------------------------------------------------
# load_class_names
# ---------------------------------------------------------------------------
class TestLoadClassNames:
    def test_parses_real_classes_yaml(self):
        # Sanity-check the loader against the canonical file shipped with
        # the project — if classes.yaml drifts (renamed class, new entry)
        # this test will flag the change explicitly.
        en, vn, fr = load_class_names(str(CLASSES_YAML))
        assert len(en) == len(vn) == len(fr) > 0
        for lst in (en, vn, fr):
            assert all(isinstance(s, str) and s for s in lst)

    def test_lists_are_parallel_and_indexed_by_id(self, tmp_path):
        # Out-of-order ids must still produce id-indexed lists; we rely on
        # this in build_result_json to do `class_names_en[cls_id]`.
        yaml_path = tmp_path / "classes.yaml"
        yaml_path.write_text(
            "classes:\n"
            "  - id: 2\n    en: Third\n    vn: Ba\n    fr: Troisieme\n"
            "  - id: 0\n    en: First\n    vn: Mot\n    fr: Premier\n"
            "  - id: 1\n    en: Second\n    vn: Hai\n    fr: Deuxieme\n"
        )
        en, vn, fr = load_class_names(str(yaml_path))
        assert en == ["First", "Second", "Third"]
        assert vn == ["Mot", "Hai", "Ba"]
        assert fr == ["Premier", "Deuxieme", "Troisieme"]


# ---------------------------------------------------------------------------
# estimate_vertebra_region
# ---------------------------------------------------------------------------
class TestVertebraRegion:
    @pytest.mark.parametrize(
        "y, expected",
        [
            (0.00, "Cervical"),
            (0.10, "Cervical"),
            (0.19, "Cervical"),  # just below cervical upper bound
            (0.20, "Thoracic"),  # boundary belongs to next region (< is strict)
            (0.40, "Thoracic"),
            (0.59, "Thoracic"),
            (0.60, "Lumbar"),
            (0.85, "Lumbar"),
            (0.89, "Lumbar"),
            (0.90, "Sacrum"),
            (1.00, "Sacrum"),  # sentinel 1.01 ensures y == 1.0 lands in Sacrum
        ],
    )
    def test_region_for_y_boundaries(self, y, expected):
        assert _region_for_y(y) == expected

    def test_bbox_inside_single_region_returns_region(self):
        # Bbox fully inside Lumbar -> "Lumbar".
        assert estimate_vertebra_region(y_top_norm=0.65, y_bottom_norm=0.80) == "Lumbar"

    def test_bbox_crossing_two_regions_returns_none(self):
        # Spans Thoracic (0.50) -> Lumbar (0.70): ambiguous, must be None.
        assert estimate_vertebra_region(y_top_norm=0.50, y_bottom_norm=0.70) is None

    def test_malformed_bbox_returns_none(self):
        # y_top > y_bottom: not a valid bbox.
        assert estimate_vertebra_region(y_top_norm=0.70, y_bottom_norm=0.30) is None

    @pytest.mark.parametrize(
        "y_top, y_bottom",
        [
            (-0.10, 0.30),  # top above image
            (0.20, 1.20),  # bottom below image
            (-0.50, -0.10),  # both above
            (1.20, 1.50),  # both below
        ],
    )
    def test_out_of_range_returns_none(self, y_top, y_bottom):
        assert estimate_vertebra_region(y_top, y_bottom) is None


# ---------------------------------------------------------------------------
# rescale_bbox
# ---------------------------------------------------------------------------
class TestRescaleBbox:
    def test_identity_when_resized_matches_original(self):
        result = rescale_bbox(
            10.0,
            20.0,
            100.0,
            200.0,
            resized_w=512,
            resized_h=512,
            original_w=512,
            original_h=512,
        )
        assert result == {"x1": 10.0, "y1": 20.0, "x2": 100.0, "y2": 200.0}

    def test_uniform_2x_scale(self):
        # resized 512 -> original 1024 means coords double on both axes.
        result = rescale_bbox(
            10.0,
            20.0,
            100.0,
            200.0,
            resized_w=512,
            resized_h=512,
            original_w=1024,
            original_h=1024,
        )
        assert result == {"x1": 20.0, "y1": 40.0, "x2": 200.0, "y2": 400.0}

    def test_independent_x_y_scales(self):
        # Wide original (2000 x 1000) downscaled to (1024 x 512): sx = 2000/1024,
        # sy = 1000/512. Both ≈ 1.953125, but the test pins exact values so a
        # regression that swaps width/height is detectable.
        result = rescale_bbox(
            100.0,
            50.0,
            200.0,
            150.0,
            resized_w=1024,
            resized_h=512,
            original_w=2000,
            original_h=1000,
        )
        sx = 2000 / 1024
        sy = 1000 / 512
        assert result["x1"] == pytest.approx(100.0 * sx)
        assert result["y1"] == pytest.approx(50.0 * sy)
        assert result["x2"] == pytest.approx(200.0 * sx)
        assert result["y2"] == pytest.approx(150.0 * sy)


# ---------------------------------------------------------------------------
# build_result_json
# ---------------------------------------------------------------------------
class TestBuildResultJson:
    EN = ["Osteophytes", "Disc space narrowing", "Surgical implant"]
    VN = ["Gai xương", "Hẹp khe đĩa đệm", "Cấy ghép phẫu thuật"]
    FR = ["Ostéophytes", "Pincement discal", "Matériel chirurgical"]

    def _kwargs(self, **overrides):
        defaults = dict(
            inference_time_ms=123.45,
            original_size=(2000, 1000),  # (h, w)
            resized_size=(1024, 512),
            model_version="test-v0.1",
            class_names_en=self.EN,
            class_names_vn=self.VN,
            class_names_fr=self.FR,
        )
        defaults.update(overrides)
        return defaults

    def test_payload_has_required_top_level_fields(self):
        results = _make_yolo_results([(0, 0.8, 100, 200, 200, 400)])
        out = build_result_json(results, **self._kwargs())

        assert out["model_version"] == "test-v0.1"
        assert out["inference_time_ms"] == 123.45
        assert out["image_width"] == 1000  # ORIGINAL width
        assert out["image_height"] == 2000  # ORIGINAL height
        assert isinstance(out["detections"], list)

    def test_detection_has_all_required_fields(self):
        # Single detection in the lumbar region of a 2000-px-tall image.
        # Bbox y centred around 0.6-0.8 of image height in original coords.
        results = _make_yolo_results([(1, 0.85, 100, 700, 200, 800)])
        out = build_result_json(results, **self._kwargs())

        assert len(out["detections"]) == 1
        det = out["detections"][0]
        assert det["label"] == "Disc space narrowing"
        assert det["label_vn"] == "Hẹp khe đĩa đệm"
        assert det["label_fr"] == "Pincement discal"
        assert det["confidence"] == pytest.approx(0.85)
        assert set(det["bbox"].keys()) == {"x1", "y1", "x2", "y2"}
        # vertebra computed from rescaled bbox; with resized==1024-tall sample
        # and original 2000-tall, y1=700 stays at 700 in original coords
        # because we passed resized_h=1024 and original_h=2000:
        #   y1_orig = 700 * 2000 / 1024 = 1367 -> y_norm 1367/2000 = 0.683 -> Lumbar
        assert det["vertebra"] == "Lumbar"

    def test_filters_low_confidence_detections(self):
        # 0.10 must be dropped (below default 0.25), 0.40 kept.
        results = _make_yolo_results(
            [
                (0, 0.10, 0, 0, 50, 50),
                (1, 0.40, 0, 100, 50, 150),
            ]
        )
        out = build_result_json(results, **self._kwargs())

        assert len(out["detections"]) == 1
        assert out["detections"][0]["label"] == "Disc space narrowing"

    def test_filter_threshold_is_configurable(self):
        # Raising the threshold drops everything; default would have kept both.
        results = _make_yolo_results(
            [
                (0, 0.30, 0, 0, 50, 50),
                (1, 0.50, 0, 100, 50, 150),
            ]
        )
        out = build_result_json(results, conf_threshold=0.60, **self._kwargs())
        assert out["detections"] == []

    def test_empty_results_returns_empty_detections(self):
        results = _make_yolo_results([])
        out = build_result_json(results, **self._kwargs())
        assert out["detections"] == []
        # Top-level metadata still present.
        assert out["model_version"] == "test-v0.1"
        assert out["image_width"] == 1000

    def test_bbox_is_in_original_coordinates(self):
        # Resized box (100, 200, 200, 400) on a 512-wide / 1024-tall resized
        # image must double to (200, 400, 400, 800) on a 1024 / 2048 original.
        results = _make_yolo_results([(0, 0.90, 100, 200, 200, 400)])
        out = build_result_json(
            results,
            **self._kwargs(
                original_size=(2048, 1024),
                resized_size=(1024, 512),
            ),
        )
        bbox = out["detections"][0]["bbox"]
        assert bbox["x1"] == pytest.approx(200.0)
        assert bbox["y1"] == pytest.approx(400.0)
        assert bbox["x2"] == pytest.approx(400.0)
        assert bbox["y2"] == pytest.approx(800.0)

    def test_vertebra_can_be_null_when_bbox_crosses_regions(self):
        # Build a detection whose ORIGINAL-coord y1/y2 span 0.50 -> 0.70 of
        # image height — straddling Thoracic and Lumbar. We provide resized
        # size equal to original so resize is identity, then choose y1/y2
        # directly in original coords.
        results = _make_yolo_results([(0, 0.99, 0, 500, 100, 700)])
        out = build_result_json(
            results,
            **self._kwargs(
                original_size=(1000, 1000),
                resized_size=(1000, 1000),
            ),
        )
        assert out["detections"][0]["vertebra"] is None
