"""Evaluation and metrics for SpineXR model."""

from pathlib import Path

import yaml
from ultralytics import YOLO

from spinexr.constants import CLASS_NAMES


def evaluate_model(
    weights_path: Path,
    data_yaml: str = "configs/data.yaml",
    split: str = "val",
    conf: float = 0.25,
    iou: float = 0.45,
) -> dict:
    """Evaluate trained model and print per-class metrics.

    Args:
        weights_path: Path to best.pt weights file.
        data_yaml: Path to dataset config.
        split: Which split to evaluate on (val or test).
        conf: Confidence threshold.
        iou: IoU threshold for NMS.

    Returns:
        Results dict with mAP and per-class AP.
    """
    model = YOLO(str(weights_path))
    results = model.val(data=data_yaml, split=split, conf=conf, iou=iou)

    # Print per-class results
    print(f"\n{'='*60}")
    print(f"Evaluation Results ({split} set)")
    print(f"{'='*60}")
    print(f"mAP@0.5:     {results.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {results.box.map:.4f}")

    print(f"\nPer-class AP@0.5:")
    for i, ap in enumerate(results.box.ap50):
        name = CLASS_NAMES[i] if i < len(CLASS_NAMES) else f"class_{i}"
        print(f"  [{i}] {name:25s}: {ap:.4f}")

    # Highlight underperforming classes
    print(f"\n⚠ Classes to watch (AP < 0.3):")
    for i, ap in enumerate(results.box.ap50):
        if ap < 0.3:
            name = CLASS_NAMES[i] if i < len(CLASS_NAMES) else f"class_{i}"
            print(f"  [{i}] {name}: {ap:.4f}")

    return {
        "map50": float(results.box.map50),
        "map": float(results.box.map),
        "per_class_ap50": {
            CLASS_NAMES[i]: float(ap) for i, ap in enumerate(results.box.ap50)
        },
    }
