"""Contract lock for the /predict output JSON (ticket AI-P1-01).

Backend (`app/schemas/inference.py::InferenceCompleteRequest`) and the agent
(`result_json: dict[str, Any]` injected verbatim into the LLM prompt) both
depend DIRECTLY on the shape produced by `build_result_json`. This file is the
canonical, executable description of that wire contract: it fails loud the
moment the payload gains, loses, or renames a field — before any drift can
reach the integrating repos.

Scope (Phase 1, per spec-phase-1 §6.1):
  * Lock the exact key set (top-level + per-detection + bbox).
  * Lock field TYPES and the closed `vertebra` vocabulary.
  * Assert the payload carries NO patient-identifying metadata (privacy is the
    load-bearing wall of Phase 1 — see spec-phase-1 §4).
  * Assert the payload is JSON-round-trippable (no numpy / bytes leakage over
    the HTTP callback).

This intentionally avoids importing pydantic / the backend package: the dev
test env (pyproject `[dev]`) has neither, and a hand-written schema is a
stronger cross-repo guard than coupling to one side's model. KEEP THE
CONSTANTS BELOW IN SYNC WITH backend `InferenceCompleteRequest` / `Detection`.
"""

import json
import re
from pathlib import Path

import pytest

from modal_app.postprocess import build_result_json, load_class_names

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASSES_YAML = PROJECT_ROOT / "configs" / "classes.yaml"

# --- The locked contract (mirror of backend InferenceCompleteRequest) --------
TOP_LEVEL_KEYS = {
    "model_version",
    "inference_time_ms",
    "image_width",
    "image_height",
    "detections",
}
DETECTION_KEYS = {"label", "label_vn", "label_fr", "confidence", "bbox", "vertebra"}
BBOX_KEYS = {"x1", "y1", "x2", "y2"}
# Closed vocabulary of the coarse 4-region heuristic (or null). The contract
# does NOT promise specific vertebra levels (e.g. "L4-L5") — see
# postprocess.estimate_vertebra_region for why Y-position can't deliver that.
VERTEBRA_VALUES = {"Cervical", "Thoracic", "Lumbar", "Sacrum", None}

# Any of these as a *token* of a key (at any depth) means a patient-identifying
# field has leaked into the output. Phase 1 must ship ZERO of these: the model
# sees a de-identified image and returns only detections.
#
# Matched against tokens (key split on non-alphanumerics), NOT raw substrings —
# otherwise "age" would falsely flag "im[age]_width". So "patient_name",
# "s3_key", "study_id" trip it, while "image_width" / "label_vn" do not.
FORBIDDEN_KEY_TOKENS = frozenset(
    {
        "patient",
        "name",
        "dob",
        "birth",
        "age",
        "sex",
        "gender",
        "exif",
        "metadata",
        "study",
        "series",
        "accession",
        "s3",
        "key",
        "path",
        "file",
        "filename",
        "filepath",
        "url",
        "uri",
        "ssn",
        "mrn",
        "phone",
        "email",
        "address",
    }
)


# ---------------------------------------------------------------------------
# Minimal fake YOLO output — self-contained so this file doesn't import test
# internals from test_modal_postprocess and doesn't pull in torch.
# ---------------------------------------------------------------------------
class _FakeTensor:
    def __init__(self, values):
        self._values = values

    def tolist(self):
        return list(self._values)


class _FakeBox:
    def __init__(self, cls_id, conf, x1, y1, x2, y2):
        self.cls = [cls_id]
        self.conf = [conf]
        self.xyxy = [_FakeTensor([x1, y1, x2, y2])]


class _FakeResult:
    def __init__(self, boxes):
        self.boxes = boxes


def _yolo_results(detections):
    return [_FakeResult([_FakeBox(*d) for d in detections])]


@pytest.fixture
def payload():
    """A representative payload built with the REAL classes.yaml + real builder.

    Three detections covering: a clean single-region vertebra (Lumbar), and a
    boundary-straddling box that must resolve to vertebra=null. Original size is
    2000x1000 so y-coords map to recognisable regions.
    """
    en, vn, fr = load_class_names(str(CLASSES_YAML))
    results = _yolo_results(
        [
            (0, 0.91, 100, 1300, 200, 1500),  # Lumbar (y_norm ~0.65-0.75)
            (1, 0.80, 120, 1000, 240, 1400),  # straddles Thoracic/Lumbar -> null
        ]
    )
    return build_result_json(
        results,
        inference_time_ms=123.45,
        original_size=(2000, 1000),  # (h, w)
        resized_size=(2000, 1000),  # identity resize keeps y-coords intuitive
        model_version="yolo11s-p2-2026-05-18",
        class_names_en=en,
        class_names_vn=vn,
        class_names_fr=fr,
    )


def _iter_keys(obj):
    """Yield every dict key appearing anywhere in a nested JSON structure."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _iter_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_keys(item)


# ---------------------------------------------------------------------------
# Top-level shape
# ---------------------------------------------------------------------------
class TestTopLevelContract:
    def test_top_level_keys_are_exactly_the_contract(self, payload):
        # Equality (not subset): a NEW key must fail too, so accidental leakage
        # of e.g. an internal debug field is caught.
        assert set(payload.keys()) == TOP_LEVEL_KEYS

    def test_top_level_types(self, payload):
        assert isinstance(payload["model_version"], str) and payload["model_version"]
        assert isinstance(payload["inference_time_ms"], float)
        assert isinstance(payload["image_width"], int)
        assert isinstance(payload["image_height"], int)
        assert isinstance(payload["detections"], list)

    def test_image_dimensions_are_original_upload_size(self, payload):
        # Needed by the frontend to overlay bboxes on the source image; these
        # are dimensions, NOT identifying metadata.
        assert payload["image_width"] == 1000
        assert payload["image_height"] == 2000


# ---------------------------------------------------------------------------
# Per-detection shape
# ---------------------------------------------------------------------------
class TestDetectionContract:
    def test_each_detection_has_exactly_the_contract_keys(self, payload):
        assert payload["detections"], "fixture must produce at least one detection"
        for det in payload["detections"]:
            assert set(det.keys()) == DETECTION_KEYS

    def test_label_fields_are_nonempty_strings(self, payload):
        for det in payload["detections"]:
            for field in ("label", "label_vn", "label_fr"):
                assert isinstance(det[field], str) and det[field]

    def test_confidence_is_float_in_unit_range(self, payload):
        for det in payload["detections"]:
            assert isinstance(det["confidence"], float)
            assert 0.0 <= det["confidence"] <= 1.0

    def test_bbox_keys_and_numeric_types(self, payload):
        for det in payload["detections"]:
            bbox = det["bbox"]
            assert set(bbox.keys()) == BBOX_KEYS
            for coord in BBOX_KEYS:
                assert isinstance(bbox[coord], (int, float))
                assert not isinstance(bbox[coord], bool)

    def test_vertebra_is_in_closed_vocabulary(self, payload):
        for det in payload["detections"]:
            assert det["vertebra"] in VERTEBRA_VALUES

    def test_at_least_one_null_vertebra_is_representable(self, payload):
        # The straddling box in the fixture proves null is a real, reachable
        # value of the contract (consumers must handle it).
        assert any(det["vertebra"] is None for det in payload["detections"])


# ---------------------------------------------------------------------------
# Privacy + transport guarantees (the AI-P1-01 acceptance criteria)
# ---------------------------------------------------------------------------
class TestNoIdentifyingMetadata:
    def test_no_forbidden_keys_anywhere(self, payload):
        offenders = [
            key
            for key in _iter_keys(payload)
            if FORBIDDEN_KEY_TOKENS & set(re.split(r"[^a-z0-9]+", key.lower()))
        ]
        assert offenders == [], f"identifying field(s) leaked into output: {offenders}"

    def test_empty_detections_still_carries_no_identifiers(self):
        en, vn, fr = load_class_names(str(CLASSES_YAML))
        out = build_result_json(
            _yolo_results([]),
            inference_time_ms=10.0,
            original_size=(512, 512),
            resized_size=(512, 512),
            model_version="yolo11s-p2-2026-05-18",
            class_names_en=en,
            class_names_vn=vn,
            class_names_fr=fr,
        )
        assert out["detections"] == []
        assert set(out.keys()) == TOP_LEVEL_KEYS


class TestJsonRoundTrip:
    def test_payload_is_json_serializable_and_stable(self, payload):
        # The callback POSTs this as JSON; numpy scalars / bytes would raise
        # here. Round-trip must preserve the exact structure.
        encoded = json.dumps(payload)
        assert json.loads(encoded) == payload
