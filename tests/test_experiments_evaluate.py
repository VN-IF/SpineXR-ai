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

        assert m["schema_version"] == 2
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


# ---------------------------------------------------------------------------
# Error analysis: the three outputs that decide what to build next.
#
# Rare-class ground truth landing in the background column means the detector
# never found it. Landing in another lesion's column means it was found and
# misnamed. Those call for different fixes, and the measured class sizes rule
# out a third explanation: the rare classes are LARGE (Vertebral collapse is
# 89% large, 0% small), so a finer stride is not the answer either way.
# ---------------------------------------------------------------------------

RICH_GT = {
    "images": [{"id": 1, "file_name": "a.jpg", "width": 400, "height": 400}],
    "annotations": [
        # class 0, large: 100x100 = 10000 px2
        {
            "id": 1,
            "image_id": 1,
            "category_id": 0,
            "bbox": [10.0, 10.0, 100.0, 100.0],
            "area": 10000.0,
            "iscrowd": 0,
        },
        # class 1, small: 20x20 = 400 px2
        {
            "id": 2,
            "image_id": 1,
            "category_id": 1,
            "bbox": [200.0, 200.0, 20.0, 20.0],
            "area": 400.0,
            "iscrowd": 0,
        },
    ],
    "categories": [{"id": 0, "name": "Osteophytes"}, {"id": 1, "name": "Disc space narrowing"}],
}


@pytest.fixture
def rich_gt(tmp_dir):
    path = tmp_dir / "rich_gt.json"
    path.write_text(json.dumps(RICH_GT))
    return path


def _matrix(metrics):
    """(axes, matrix) with rows = ground truth, columns = prediction."""
    return metrics["confusion"]["axes"], metrics["confusion"]["matrix"]


class TestConfusionMatrix:
    def test_axes_end_with_background(self, tmp_dir, rich_gt):
        m = evaluate_predictions(rich_gt, _preds(tmp_dir, []), split="val")

        axes, matrix = _matrix(m)
        assert axes == ["Osteophytes", "Disc space narrowing", "background"]
        assert len(matrix) == len(axes) and all(len(row) == len(axes) for row in matrix)

    def test_a_correct_detection_lands_on_the_diagonal(self, tmp_dir, rich_gt):
        hit = {"image_id": 1, "category_id": 0, "bbox": [10.0, 10.0, 100.0, 100.0], "score": 0.9}

        axes, matrix = _matrix(evaluate_predictions(rich_gt, _preds(tmp_dir, [hit]), split="val"))

        assert matrix[0][0] == 1

    def test_missed_ground_truth_lands_in_the_background_column(self, tmp_dir, rich_gt):
        """The reading that matters: of this class's GT, how much was never found."""
        axes, matrix = _matrix(evaluate_predictions(rich_gt, _preds(tmp_dir, []), split="val"))

        assert matrix[0][-1] == 1
        assert matrix[1][-1] == 1

    def test_a_well_placed_box_with_the_wrong_class_lands_off_diagonal(self, tmp_dir, rich_gt):
        """Found but misnamed is a different disease from never found, and the
        matrix must be able to tell them apart -- so matching is class-agnostic."""
        wrong = {"image_id": 1, "category_id": 1, "bbox": [10.0, 10.0, 100.0, 100.0], "score": 0.9}

        axes, matrix = _matrix(evaluate_predictions(rich_gt, _preds(tmp_dir, [wrong]), split="val"))

        assert matrix[0][1] == 1
        assert matrix[0][-1] == 0

    def test_a_spurious_prediction_lands_in_the_background_row(self, tmp_dir, rich_gt):
        ghost = {"image_id": 1, "category_id": 0, "bbox": [350.0, 10.0, 30.0, 30.0], "score": 0.9}

        axes, matrix = _matrix(evaluate_predictions(rich_gt, _preds(tmp_dir, [ghost]), split="val"))

        assert matrix[-1][0] == 1

    def test_low_confidence_boxes_are_excluded_from_the_matrix(self, tmp_dir, rich_gt):
        """The matrix uses the operating threshold, not the protocol's 0.001.

        At eval-grade confidence every image carries hundreds of near-zero
        boxes and the matrix stops being readable. That is a legibility
        choice about a diagnostic, not a change to any reported metric.
        """
        faint = {"image_id": 1, "category_id": 0, "bbox": [10.0, 10.0, 100.0, 100.0], "score": 0.01}

        axes, matrix = _matrix(evaluate_predictions(rich_gt, _preds(tmp_dir, [faint]), split="val"))

        assert matrix[0][0] == 0
        assert matrix[0][-1] == 1

    def test_one_ground_truth_box_is_claimed_only_once(self, tmp_dir, rich_gt):
        """Two overlapping predictions: one matches, the other is spurious."""
        a = {"image_id": 1, "category_id": 0, "bbox": [10.0, 10.0, 100.0, 100.0], "score": 0.9}
        b = {"image_id": 1, "category_id": 0, "bbox": [12.0, 12.0, 100.0, 100.0], "score": 0.8}

        axes, matrix = _matrix(evaluate_predictions(rich_gt, _preds(tmp_dir, [a, b]), split="val"))

        assert matrix[0][0] == 1
        assert matrix[-1][0] == 1


class TestFalseNegativesByArea:
    def test_missed_boxes_are_bucketed_by_coco_area(self, tmp_dir, rich_gt):
        m = evaluate_predictions(rich_gt, _preds(tmp_dir, []), split="val")

        assert m["fn_by_area"]["Osteophytes"]["large"] == 1
        assert m["fn_by_area"]["Disc space narrowing"]["small"] == 1

    def test_a_found_box_is_not_counted_as_a_miss(self, tmp_dir, rich_gt):
        hit = {"image_id": 1, "category_id": 0, "bbox": [10.0, 10.0, 100.0, 100.0], "score": 0.9}

        m = evaluate_predictions(rich_gt, _preds(tmp_dir, [hit]), split="val")

        assert m["fn_by_area"]["Osteophytes"] == {"small": 0, "medium": 0, "large": 0}

    def test_every_class_appears_even_with_nothing_missed(self, tmp_dir, rich_gt):
        m = evaluate_predictions(rich_gt, _preds(tmp_dir, []), split="val")

        assert set(m["fn_by_area"]) == {"Osteophytes", "Disc space narrowing"}


class TestPerClassPrecisionRecall:
    def test_a_perfect_class_scores_one(self, tmp_dir, rich_gt):
        hit = {"image_id": 1, "category_id": 0, "bbox": [10.0, 10.0, 100.0, 100.0], "score": 0.9}

        m = evaluate_predictions(rich_gt, _preds(tmp_dir, [hit]), split="val")

        assert m["per_class"]["Osteophytes"]["precision"] == pytest.approx(1.0)
        assert m["per_class"]["Osteophytes"]["recall"] == pytest.approx(1.0)

    def test_a_class_with_no_predictions_scores_zero_recall(self, tmp_dir, rich_gt):
        m = evaluate_predictions(rich_gt, _preds(tmp_dir, []), split="val")

        assert m["per_class"]["Disc space narrowing"]["recall"] == pytest.approx(0.0)

    def test_a_spurious_prediction_costs_precision(self, tmp_dir, rich_gt):
        hit = {"image_id": 1, "category_id": 0, "bbox": [10.0, 10.0, 100.0, 100.0], "score": 0.9}
        ghost = {"image_id": 1, "category_id": 0, "bbox": [350.0, 10.0, 30.0, 30.0], "score": 0.8}

        m = evaluate_predictions(rich_gt, _preds(tmp_dir, [hit, ghost]), split="val")

        assert m["per_class"]["Osteophytes"]["precision"] == pytest.approx(0.5)


class TestHeadlineMetricsSurviveTheProtocolMaxDet:
    """Our protocol sets max_det=300, and that silently zeroed mAP@0.5:0.95.

    pycocotools computes stats[0] as _summarize(1), whose maxDets argument
    defaults to 100 and is then looked up in params.maxDets. With [1, 10, 300]
    the lookup finds nothing and returns the -1 sentinel. Every other stat
    passes maxDets explicitly, so only the one headline number broke -- and the
    sentinel clamp turned it into a plausible 0.0000 sitting next to a healthy
    map50.

    Observed on a real 10-epoch run: map50=0.165, map75=0.038, map50_95=0.0.
    """

    def test_map50_95_is_positive_whenever_map50_is(self, tmp_dir, gt_file):
        m = evaluate_predictions(gt_file, _preds(tmp_dir, [_hit()]), split="val")

        assert m["global"]["map50"] > 0
        assert m["global"]["map50_95"] > 0, (
            "mAP@0.5:0.95 is zero while mAP@0.5 is not — the maxDets lookup "
            "in pycocotools' stats vector has been reintroduced"
        )

    def test_map50_95_lies_between_map75_and_map50(self, tmp_dir, gt_file):
        """It averages ten IoU thresholds spanning both, so it must.

        Tolerance on both sides: a perfect prediction drives all three to 1.0,
        where their order is decided by floating-point noise rather than by
        anything meaningful.
        """
        m = evaluate_predictions(gt_file, _preds(tmp_dir, [_hit()]), split="val")
        g = m["global"]
        eps = 1e-9

        assert g["map75"] <= g["map50_95"] + eps
        assert g["map50_95"] <= g["map50"] + eps

    def test_metrics_do_not_depend_on_the_stats_vector(self):
        """Guards the fix itself: reading stats would reintroduce the trap."""
        import inspect

        from spinexr.experiments import evaluate as mod

        assert "coco_eval.stats" not in inspect.getsource(mod._summary)
