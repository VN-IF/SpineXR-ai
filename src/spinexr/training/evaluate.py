"""Evaluation and metrics for SpineXR model.

Implements the full evaluation pipeline of issue #8:
    - Global mAP@0.5, mAP@0.5:0.95, Precision, Recall.
    - Per-class AP@0.5, AP@0.5:0.95, Precision, Recall, GT bbox count.
    - Confusion matrix (raw count grid).
    - Optional 10-sample pred-vs-GT visualisation.
    - Weak-class flag (any class with AP@0.5 < 0.3).

The output dict is JSON-serialisable and stable across runs so two
eval files can be diffed side-by-side.
"""

import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from spinexr.constants import CLASS_NAMES, NUM_CLASSES

# Threshold below which a class is flagged for team review (issue #8 TN3).
WEAK_AP50_THRESHOLD = 0.3


def _resolve_split(data_yaml: str | Path, split: str) -> tuple[Path | None, Path]:
    """Return (absolute path of <split>.txt, dataset root) from data.yaml."""
    data_yaml_path = Path(data_yaml).resolve()
    with open(data_yaml_path) as f:
        data_cfg = yaml.safe_load(f) or {}
    data_root = (data_yaml_path.parent / data_cfg.get("path", ".")).resolve()
    split_rel = data_cfg.get(split)
    split_file = (data_root / split_rel).resolve() if split_rel else None
    return split_file, data_root


def _count_gt_per_class(split_file: Path, data_root: Path) -> dict[str, int]:
    """Count ground-truth bboxes per class by walking the YOLO label files.

    Empty / missing label files are skipped (they are valid negative samples).
    Counts are keyed by class name (English) and include all 7 classes even
    if a class has zero GT in the split, so the schema is stable.
    """
    counts: Counter[int] = Counter()
    with open(split_file) as f:
        for line in f:
            img_rel = line.strip()
            if not img_rel:
                continue
            label_rel = img_rel.replace("images/", "labels/").rsplit(".", 1)[0] + ".txt"
            label_path = (data_root / label_rel).resolve()
            if not label_path.exists():
                continue
            with open(label_path) as lf:
                for raw in lf:
                    raw = raw.strip()
                    if not raw:
                        continue
                    counts[int(raw.split()[0])] += 1
    return {
        (CLASS_NAMES[i] if i < len(CLASS_NAMES) else f"class_{i}"): int(counts.get(i, 0))
        for i in range(NUM_CLASSES)
    }


def _per_class_metrics(box, names: list[str]) -> dict[str, dict[str, float]]:
    """Extract per-class P / R / AP@50 / AP@50-95 from a ultralytics box object.

    box.p / box.r / box.ap50 / box.ap are parallel arrays whose length equals
    `len(box.ap_class_index)`; ultralytics omits classes the validator never
    saw a prediction for. We fan back out to the full 7-class schema with
    zeros for missing entries so the output JSON is shape-stable.
    """
    ap_class_index = list(getattr(box, "ap_class_index", []) or [])
    p_arr = list(getattr(box, "p", []) or [])
    r_arr = list(getattr(box, "r", []) or [])
    ap50_arr = list(getattr(box, "ap50", []) or [])
    ap_arr = list(getattr(box, "ap", []) or [])

    by_idx: dict[int, dict[str, float]] = {}
    for arr_pos, cls_idx in enumerate(ap_class_index):
        cls_idx = int(cls_idx)
        ap = ap_arr[arr_pos] if arr_pos < len(ap_arr) else 0.0
        ap_mean = float(ap.mean()) if hasattr(ap, "mean") else float(ap)
        by_idx[cls_idx] = {
            "precision": float(p_arr[arr_pos]) if arr_pos < len(p_arr) else 0.0,
            "recall": float(r_arr[arr_pos]) if arr_pos < len(r_arr) else 0.0,
            "ap50": float(ap50_arr[arr_pos]) if arr_pos < len(ap50_arr) else 0.0,
            "ap50_95": ap_mean,
        }

    zero = {"precision": 0.0, "recall": 0.0, "ap50": 0.0, "ap50_95": 0.0}
    return {
        (names[i] if i < len(names) else f"class_{i}"): by_idx.get(i, dict(zero))
        for i in range(len(names))
    }


def _confusion_matrix(results) -> list[list[int]] | None:
    """Return ultralytics confusion matrix as a nested int list, or None."""
    cm = getattr(results, "confusion_matrix", None)
    matrix = getattr(cm, "matrix", None) if cm is not None else None
    if matrix is None:
        return None
    return np.asarray(matrix).astype(int).tolist()


def _print_summary(metrics: dict) -> None:
    g = metrics["global"]
    header = (
        f"Evaluation Results ({metrics['split']} set, "
        f"conf={metrics['conf']}, iou={metrics['iou']}, tta={metrics['augment']})"
    )
    bar = "=" * max(70, len(header))
    print(f"\n{bar}\n{header}\n{bar}")
    print(f"mAP@0.5:      {g['map50']:.4f}")
    print(f"mAP@0.5:0.95: {g['map50_95']:.4f}")
    print(f"Precision:    {g['precision']:.4f}")
    print(f"Recall:       {g['recall']:.4f}")

    print("\nPer-class:")
    print(f"  {'Class':25s}  {'AP@50':>7} {'AP@50-95':>9}  {'P':>6} {'R':>6}  {'GT':>5}")
    for name, v in metrics["per_class"].items():
        print(
            f"  {name:25s}  "
            f"{v['ap50']:>7.4f} {v['ap50_95']:>9.4f}  "
            f"{v['precision']:>6.3f} {v['recall']:>6.3f}  "
            f"{v['gt_count']:>5d}"
        )

    weak = metrics["weak_classes_ap50_lt_0_3"]
    print(f"\nClasses to watch (AP@50 < {WEAK_AP50_THRESHOLD}):")
    print(f"  {', '.join(weak) if weak else '(none)'}")


def evaluate_model(
    weights_path: Path,
    data_yaml: str = "configs/data.yaml",
    split: str = "val",
    conf: float = 0.001,
    iou: float = 0.6,
    augment: bool = True,
) -> dict:
    """Run ultralytics val + assemble the full issue-#8 metrics dict.

    Defaults (conf=0.001, iou=0.6) match the Ultralytics val protocol used
    by the VinDr-SpineXR MICCAI 2021 baseline so our mAP is directly
    comparable to the published 33.15% mAP@0.5. Issue #8 technical notes
    suggested conf=0.25 / iou=0.45 (the YOLO predict defaults) — fine for
    a deployment-threshold snapshot, but they under-count recall and make
    the model look worse than it is on the same model. Override via the
    `conf` / `iou` args when you need that snapshot.
    """
    model = YOLO(str(weights_path))
    results = model.val(
        data=data_yaml,
        split=split,
        conf=conf,
        iou=iou,
        augment=augment,
    )

    box = results.box
    per_class = _per_class_metrics(box, CLASS_NAMES)

    split_file, data_root = _resolve_split(data_yaml, split)
    gt_counts = (
        _count_gt_per_class(split_file, data_root)
        if split_file is not None and split_file.exists()
        else {name: 0 for name in CLASS_NAMES}
    )

    metrics = {
        "split": split,
        "conf": conf,
        "iou": iou,
        "augment": augment,
        "weights": str(weights_path),
        "global": {
            "map50": float(box.map50),
            "map50_95": float(box.map),
            "precision": float(box.mp),
            "recall": float(box.mr),
        },
        "per_class": {
            name: {**vals, "gt_count": gt_counts.get(name, 0)} for name, vals in per_class.items()
        },
        "confusion_matrix": _confusion_matrix(results),
        # background is the last row/column in ultralytics' convention.
        "confusion_matrix_axes": [*CLASS_NAMES, "background"],
        "weak_classes_ap50_lt_0_3": [
            name for name, vals in per_class.items() if vals["ap50"] < WEAK_AP50_THRESHOLD
        ],
    }

    _print_summary(metrics)
    return metrics


# ---------------------------------------------------------------------------
# Visualisation — issue #8 acceptance criterion 6
# ---------------------------------------------------------------------------
def _draw_boxes(
    img: np.ndarray,
    boxes_xyxy: list[tuple[int, int, int, int]],
    labels: list[str],
    color: tuple[int, int, int],
    label_below: bool = False,
) -> None:
    """In-place draw rectangles + labels on `img`."""
    h = img.shape[0]
    for (x1, y1, x2, y2), label in zip(boxes_xyxy, labels, strict=False):
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        ty = min(y2 + 15, h - 5) if label_below else max(y1 - 5, 12)
        cv2.putText(img, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def _read_gt_boxes(label_path: Path, img_w: int, img_h: int) -> tuple[list, list[str]]:
    if not label_path.exists():
        return [], []
    boxes, labels = [], []
    with open(label_path) as f:
        for raw in f:
            parts = raw.strip().split()
            if len(parts) < 5:
                continue
            cid = int(parts[0])
            cx, cy, bw, bh = (float(x) for x in parts[1:5])
            x1 = int((cx - bw / 2) * img_w)
            y1 = int((cy - bh / 2) * img_h)
            x2 = int((cx + bw / 2) * img_w)
            y2 = int((cy + bh / 2) * img_h)
            boxes.append((x1, y1, x2, y2))
            name = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else f"c{cid}"
            labels.append(f"GT:{name}")
    return boxes, labels


def visualize_predictions(
    weights_path: Path,
    data_yaml: str,
    split: str,
    output_dir: Path,
    n_samples: int = 10,
    conf: float = 0.25,
    iou: float = 0.45,
    seed: int = 42,
) -> list[Path]:
    """Save `n_samples` images with GT (green) and predictions (red) drawn.

    Vis uses conf=0.25 by default — higher than the eval pass — because at
    eval-grade conf=0.001 every image is saturated with low-confidence
    boxes that are unreadable for a human. The vis threshold is a UX
    choice, not a metric choice.
    """
    split_file, data_root = _resolve_split(data_yaml, split)
    if split_file is None or not split_file.exists():
        return []

    with open(split_file) as f:
        image_paths = [(data_root / line.strip()).resolve() for line in f if line.strip()]
    if not image_paths:
        return []

    rng = random.Random(seed)
    sample_paths = rng.sample(image_paths, min(n_samples, len(image_paths)))

    output_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights_path))
    saved: list[Path] = []

    for img_path in sample_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        label_path = Path(str(img_path).replace("images", "labels").rsplit(".", 1)[0] + ".txt")
        gt_boxes, gt_labels = _read_gt_boxes(label_path, w, h)
        _draw_boxes(img, gt_boxes, gt_labels, color=(0, 200, 0), label_below=False)

        pred = model.predict(str(img_path), conf=conf, iou=iou, verbose=False)[0]
        pred_boxes, pred_labels = [], []
        for b in pred.boxes:
            xy = b.xyxy[0].tolist()
            cid = int(b.cls[0].item())
            score = float(b.conf[0].item())
            pred_boxes.append(tuple(int(v) for v in xy))
            name = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else f"c{cid}"
            pred_labels.append(f"P:{name} {score:.2f}")
        _draw_boxes(img, pred_boxes, pred_labels, color=(0, 0, 220), label_below=True)

        out_path = output_dir / img_path.name
        cv2.imwrite(str(out_path), img)
        saved.append(out_path)

    return saved
