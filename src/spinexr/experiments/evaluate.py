"""The single place a headline number is produced.

Adapters emit raw predictions; this module turns them into metrics. That
split is the entire point of the package. Each framework computes mAP its own
way — 101-point interpolation versus trapezoid, different IoU matching, its
own NMS defaults — so comparing Ultralytics' number against MMDetection's is
comparing two different measurements and calling the difference a result.

pycocotools is also the right comparator for the published VinDr-SpineXR
baseline, which reports COCO-style AP@0.5 = 33.15%. Reading Ultralytics' mAP
and setting it beside that figure, as the previous code did, was comparing
against a number computed by other means.
"""

import contextlib
import io
import json
from collections import Counter
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from spinexr.experiments import PROTOCOL, PROTOCOL_VERSION

SCHEMA_VERSION = 1
GLOBAL_KEYS = ("map50_95", "map50", "map75", "ap_small", "ap_medium", "ap_large", "ar100")


def _score(value) -> float:
    """Clamp pycocotools' -1 sentinel to 0.0.

    COCOeval writes -1 for "nothing to average here" -- no ground truth in an
    area bucket, or no match at any IoU threshold. That is a sentinel, not a
    score, and letting it through would be actively harmful: -1 sorts BELOW
    0, so a model that detected nothing would rank as worse than one scoring
    zero, and any delta against a baseline would be arithmetic on a flag.

    A model that found nothing scored zero. Say zero.
    """
    number = float(value)
    return 0.0 if number < 0 else number


def _summary(stats) -> dict[str, float]:
    """COCOeval.stats is a fixed 12-element vector; name the ones we report."""
    return {
        "map50_95": _score(stats[0]),
        "map50": _score(stats[1]),
        "map75": _score(stats[2]),
        "ap_small": _score(stats[3]),
        "ap_medium": _score(stats[4]),
        "ap_large": _score(stats[5]),
        "ar100": _score(stats[8]),
    }


def _gt_counts(coco_gt: COCO) -> Counter:
    return Counter(a["category_id"] for a in coco_gt.dataset["annotations"])


def _per_class(coco_eval, coco_gt: COCO, categories: list[dict]) -> dict[str, dict]:
    """AP@50 and AP@75 per class, plus the ground-truth box count for context.

    `coco_eval.eval["precision"]` has shape
    [iou_thr, recall, category, area_range, max_det]. IoU thresholds run from
    0.50 in 0.05 steps, so index 0 is AP@50 and index 5 is AP@75. Area range 0
    is "all"; max_det index -1 is the largest setting.

    pycocotools writes -1 for a class it never scored; those entries are
    dropped before averaging rather than counted as zero, which would silently
    drag a class's AP down for a reason that has nothing to do with the model.
    """
    counts = _gt_counts(coco_gt)
    precision = coco_eval.eval["precision"]
    out: dict[str, dict] = {}

    for idx, cat in enumerate(categories):
        row: dict[str, float | int] = {}
        for label, iou_idx in (("ap50", 0), ("ap75", 5)):
            values = precision[iou_idx, :, idx, 0, -1]
            valid = values[values > -1]
            row[label] = float(valid.mean()) if valid.size else 0.0
        row["gt_count"] = int(counts.get(cat["id"], 0))
        out[cat["name"]] = row
    return out


def evaluate_predictions(gt_path: Path, pred_path: Path, split: str) -> dict:
    """Score `pred_path` against `gt_path` and return a stable metrics dict."""
    predictions = json.loads(Path(pred_path).read_text())
    predictions = [p for p in predictions if p["score"] >= PROTOCOL["score_threshold"]]

    # pycocotools prints progress to stdout; suppress it so CLI output stays readable.
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(gt_path))
        categories = sorted(coco_gt.dataset["categories"], key=lambda c: c["id"])

        if predictions:
            coco_eval = COCOeval(coco_gt, coco_gt.loadRes(predictions), iouType="bbox")
            coco_eval.params.maxDets = [1, 10, int(PROTOCOL["max_det"])]
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()
            global_metrics = _summary(coco_eval.stats)
            per_class = _per_class(coco_eval, coco_gt, categories)
        else:
            # No detections is a legitimate result, not an error: a collapsed
            # model must still produce a full-shaped report rather than a hole.
            counts = _gt_counts(coco_gt)
            global_metrics = dict.fromkeys(GLOBAL_KEYS, 0.0)
            per_class = {
                c["name"]: {"ap50": 0.0, "ap75": 0.0, "gt_count": int(counts.get(c["id"], 0))}
                for c in categories
            }

    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "split": split,
        "global": global_metrics,
        "per_class": per_class,
    }


def write_metrics(metrics: dict, out_path: Path) -> None:
    """Write metrics with sorted keys so two runs diff readably in git."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2, sort_keys=True))
