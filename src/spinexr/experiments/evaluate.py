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

# 2: added `confusion`, `fn_by_area`, and precision/recall inside per_class.
# Bumped rather than left alone because a report reading a v1 file has to be
# able to say WHY a section is empty -- "this run predates the analysis" is a
# different statement from "this model produced nothing".
SCHEMA_VERSION = 2
ERROR_ANALYSIS_SCHEMA = 2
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


def _mean_over_valid(block) -> float:
    """Mean of a precision/recall slice, ignoring pycocotools' -1 sentinels."""
    valid = block[block > -1]
    return float(valid.mean()) if valid.size else 0.0


def _summary(coco_eval) -> dict[str, float]:
    """Report metrics from the precision array, NOT from COCOeval.stats.

    stats[0] -- mAP@0.5:0.95, a headline number -- is computed inside
    pycocotools as `_summarize(1)`, whose maxDets argument DEFAULTS to 100 and
    is then looked up in params.maxDets. Our protocol sets max_det=300, so
    params.maxDets is [1, 10, 300], 100 is not in it, the lookup returns an
    empty index, and stats[0] comes back as the -1 sentinel. Every other stat
    passes maxDets explicitly and is unaffected, which is why only this one
    broke -- and why it looked like a real zero next to a healthy map50.

    Observed on a real run: map50=0.165, map75=0.038, and map50_95=0.0000
    exactly. The sentinel clamp added earlier, correct in itself, turned an
    obvious error into a plausible number.

    Reading the array directly means every figure uses the same maxDets, which
    is what "protocol" is supposed to mean, and removes any dependence on the
    layout of a 12-element vector.

    precision has shape [iou, recall, category, area, maxdet]; iou index 0 is
    0.50 and index 5 is 0.75; area 0/1/2/3 is all/small/medium/large; maxdet
    index -1 is our configured value.
    """
    precision = coco_eval.eval["precision"]
    recall = coco_eval.eval["recall"]

    return {
        "map50_95": _mean_over_valid(precision[:, :, :, 0, -1]),
        "map50": _mean_over_valid(precision[0, :, :, 0, -1]),
        "map75": _mean_over_valid(precision[5, :, :, 0, -1]),
        "ap_small": _mean_over_valid(precision[:, :, :, 1, -1]),
        "ap_medium": _mean_over_valid(precision[:, :, :, 2, -1]),
        "ap_large": _mean_over_valid(precision[:, :, :, 3, -1]),
        "ar100": _mean_over_valid(recall[:, :, 0, -1]),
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


# Threshold for the diagnostics below. NOT the protocol's 0.001: at eval-grade
# confidence every image carries hundreds of near-zero boxes, the matrix fills
# with noise and stops being readable. This is a legibility choice about a
# diagnostic and changes no reported metric -- exactly as conf=0.25 is for the
# qualitative overlays.
CONFUSION_CONF = 0.25
MATCH_IOU = 0.5
AREA_SMALL, AREA_MEDIUM = 32**2, 96**2


def _iou(a: list[float], b: list[float]) -> float:
    """IoU of two COCO xywh boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _area_bucket(area: float) -> str:
    if area < AREA_SMALL:
        return "small"
    return "medium" if area < AREA_MEDIUM else "large"


def _analyse_errors(coco_gt: COCO, predictions: list[dict], categories: list[dict]) -> dict:
    """Confusion matrix, missed boxes by size, and per-class P/R at the
    operating threshold.

    These three answer the question that decides what to build next. Rare-class
    ground truth in the background column means the detector never found it.
    In another lesion's column means it was found and misnamed. Those need
    different fixes.

    Matching is deliberately CLASS-AGNOSTIC: a prediction claims the
    best-overlapping unclaimed box regardless of label, which is the only way
    the matrix can distinguish "misnamed" from "missed". Greedy by descending
    score, each ground-truth box claimed at most once.
    """
    index = {c["id"]: i for i, c in enumerate(sorted(categories, key=lambda c: c["id"]))}
    names = [c["name"] for c in sorted(categories, key=lambda c: c["id"])]
    n = len(names)
    bg = n  # background is the last row and column

    matrix = [[0] * (n + 1) for _ in range(n + 1)]
    fn_by_area = {name: {"small": 0, "medium": 0, "large": 0} for name in names}

    gt_by_image: dict[int, list[dict]] = {}
    for ann in coco_gt.dataset["annotations"]:
        gt_by_image.setdefault(ann["image_id"], []).append(ann)

    pred_by_image: dict[int, list[dict]] = {}
    for pred in predictions:
        if pred["score"] >= CONFUSION_CONF:
            pred_by_image.setdefault(pred["image_id"], []).append(pred)

    for image_id in set(gt_by_image) | set(pred_by_image):
        gts = gt_by_image.get(image_id, [])
        preds = sorted(pred_by_image.get(image_id, []), key=lambda p: -p["score"])
        claimed: set[int] = set()

        for pred in preds:
            best, best_iou = None, MATCH_IOU
            for i, gt in enumerate(gts):
                if i in claimed:
                    continue
                overlap = _iou(gt["bbox"], pred["bbox"])
                if overlap >= best_iou:
                    best, best_iou = i, overlap
            if best is None:
                matrix[bg][index[pred["category_id"]]] += 1
            else:
                claimed.add(best)
                matrix[index[gts[best]["category_id"]]][index[pred["category_id"]]] += 1

        for i, gt in enumerate(gts):
            if i in claimed:
                continue
            row = index[gt["category_id"]]
            matrix[row][bg] += 1
            area = gt.get("area") or (gt["bbox"][2] * gt["bbox"][3])
            fn_by_area[names[row]][_area_bucket(area)] += 1

    pr: dict[str, dict[str, float]] = {}
    for i, name in enumerate(names):
        tp = matrix[i][i]
        fp = sum(matrix[r][i] for r in range(n + 1)) - tp
        fn = sum(matrix[i][c] for c in range(n + 1)) - tp
        pr[name] = {
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
        }

    return {
        "confusion": {"axes": [*names, "background"], "matrix": matrix, "conf": CONFUSION_CONF},
        "fn_by_area": fn_by_area,
        "pr": pr,
    }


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
            global_metrics = _summary(coco_eval)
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

    # Error analysis runs on the unfiltered-by-AP view: it needs every
    # prediction above the operating threshold, matched class-agnostically,
    # which is a different question from average precision.
    errors = _analyse_errors(coco_gt, predictions, categories)
    for name, row in per_class.items():
        row.update(errors["pr"].get(name, {"precision": 0.0, "recall": 0.0}))

    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "split": split,
        "global": global_metrics,
        "per_class": per_class,
        "confusion": errors["confusion"],
        "fn_by_area": errors["fn_by_area"],
    }


def write_metrics(metrics: dict, out_path: Path) -> None:
    """Write metrics with sorted keys so two runs diff readably in git."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2, sort_keys=True))
