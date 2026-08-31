"""The one place metrics are produced. Synthetic data with known answers."""

import json

import pytest

from spinexr.experiments import PROTOCOL_VERSION
from spinexr.experiments.evaluate import evaluate_predictions, write_metrics

GT = {
    "images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 100}],
    "annotations": [
        {
            "id": 1,
            "image_id": 1,
            "category_id": 0,
            "bbox": [10.0, 10.0, 20.0, 20.0],
            "area": 400.0,
            "iscrowd": 0,
        }
    ],
    "categories": [{"id": 0, "name": "Osteophytes"}, {"id": 1, "name": "Disc space narrowing"}],
}


@pytest.fixture
def gt_file(tmp_dir):
    path = tmp_dir / "gt.json"
    path.write_text(json.dumps(GT))
    return path


def _preds(tmp_dir, entries):
    path = tmp_dir / "pred.json"
    path.write_text(json.dumps(entries))
    return path


def _hit(score=0.9, category_id=0, bbox=None):
    return {
        "image_id": 1,
        "category_id": category_id,
        "bbox": bbox or [10.0, 10.0, 20.0, 20.0],
        "score": score,
    }


class TestKnownAnswers:
    def test_perfect_prediction_scores_one(self, tmp_dir, gt_file):
        m = evaluate_predictions(gt_file, _preds(tmp_dir, [_hit()]), split="val")

        assert m["global"]["map50"] == pytest.approx(1.0)

    def test_no_predictions_scores_zero(self, tmp_dir, gt_file):
        m = evaluate_predictions(gt_file, _preds(tmp_dir, []), split="val")

        assert m["global"]["map50"] == pytest.approx(0.0)

    def test_wrong_class_scores_zero(self, tmp_dir, gt_file):
        m = evaluate_predictions(gt_file, _preds(tmp_dir, [_hit(category_id=1)]), split="val")

        assert m["global"]["map50"] == pytest.approx(0.0)

    def test_box_below_iou_threshold_scores_zero(self, tmp_dir, gt_file):
        """Shifted far enough that IoU with the ground truth box is under 0.5."""
        shifted = _hit(bbox=[26.0, 26.0, 20.0, 20.0])

        m = evaluate_predictions(gt_file, _preds(tmp_dir, [shifted]), split="val")

        assert m["global"]["map50"] == pytest.approx(0.0)

    def test_score_below_the_frozen_threshold_is_discarded(self, tmp_dir, gt_file):
        """A detection under score_threshold must not count, however well placed."""
        m = evaluate_predictions(gt_file, _preds(tmp_dir, [_hit(score=0.0001)]), split="val")

        assert m["global"]["map50"] == pytest.approx(0.0)


class TestSentinelsNeverEscape:
    """pycocotools writes -1 for "nothing to average here".

    Observed in the real smoke run: map50_95 came back as -1.0. That is a
    sentinel, not a score, and -1 sorts BELOW 0 -- a model that detected
    nothing would rank as worse than one scoring zero, and a delta against a
    baseline would be arithmetic on a flag.
    """

    def test_no_global_metric_is_ever_negative(self, tmp_dir, gt_file):
        """A far-off box matches at no IoU threshold, so AP@0.5:0.95 has
        nothing to average."""
        miss = _hit(bbox=[80.0, 80.0, 10.0, 10.0])

        m = evaluate_predictions(gt_file, _preds(tmp_dir, [miss]), split="val")

        negative = {k: v for k, v in m["global"].items() if v < 0}
        assert not negative, f"pycocotools sentinels leaked into metrics: {negative}"

    def test_no_per_class_metric_is_ever_negative(self, tmp_dir, gt_file):
        miss = _hit(bbox=[80.0, 80.0, 10.0, 10.0])

        m = evaluate_predictions(gt_file, _preds(tmp_dir, [miss]), split="val")

        for name, row in m["per_class"].items():
            assert row["ap50"] >= 0, name
            assert row["ap75"] >= 0, name


class TestSchema:
    def test_shape_is_stable_and_covers_every_class(self, tmp_dir, gt_file):
        m = evaluate_predictions(gt_file, _preds(tmp_dir, [_hit()]), split="val")

        assert m["schema_version"] == 1
        assert m["protocol_version"] == PROTOCOL_VERSION
        assert m["split"] == "val"
        assert set(m["per_class"]) == {"Osteophytes", "Disc space narrowing"}

    def test_gt_counts_are_reported_per_class(self, tmp_dir, gt_file):
        m = evaluate_predictions(gt_file, _preds(tmp_dir, [_hit()]), split="val")

        assert m["per_class"]["Osteophytes"]["gt_count"] == 1
        assert m["per_class"]["Disc space narrowing"]["gt_count"] == 0

    def test_empty_predictions_still_produce_the_full_class_schema(self, tmp_dir, gt_file):
        """A failed or silent model must not collapse the report's shape."""
        m = evaluate_predictions(gt_file, _preds(tmp_dir, []), split="val")

        assert set(m["per_class"]) == {"Osteophytes", "Disc space narrowing"}
        assert m["per_class"]["Osteophytes"]["gt_count"] == 1

    def test_written_file_has_sorted_keys_for_readable_diffs(self, tmp_dir, gt_file):
        m = evaluate_predictions(gt_file, _preds(tmp_dir, [_hit()]), split="val")
        out = tmp_dir / "eval" / "val_metrics.json"

        write_metrics(m, out)

        text = out.read_text()
        assert text.index('"global"') < text.index('"per_class"')
        assert json.loads(text)["split"] == "val"
