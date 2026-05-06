"""Evaluation and metrics for SpineXR model."""

from pathlib import Path

from ultralytics import YOLO

from spinexr.constants import CLASS_NAMES


def evaluate_model(
    weights_path: Path,
    data_yaml: str = "configs/data.yaml",
    split: str = "val",
    conf: float = 0.001,
    iou: float = 0.6,
    augment: bool = True,
) -> dict:
    """Evaluate trained model and print per-class metrics.

    Defaults match the Ultralytics val protocol used by the VinDr-SpineXR
    MICCAI 2021 baseline (conf=0.001, iou=0.6) so our mAP is directly
    comparable to the published 33.15% mAP@0.5. A high conf threshold
    (e.g. 0.25) under-counts recall and silently makes our model look
    worse than it is.

    Args:
        weights_path: Path to best.pt weights file.
        data_yaml: Path to dataset config.
        split: Which split to evaluate on (val or test).
        conf: Confidence threshold (low for fair mAP).
        iou: IoU threshold for NMS.
        augment: Test-time augmentation. +1-3 mAP for medical detection;
            cost is ~3-4× val time. Off when you need fast smoke tests.

    Returns:
        Results dict with mAP and per-class AP.
    """
    model = YOLO(str(weights_path))
    results = model.val(
        data=data_yaml,
        split=split,
        conf=conf,
        iou=iou,
        augment=augment,
    )

    print(f"\n{'=' * 60}")
    print(f"Evaluation Results ({split} set, conf={conf}, iou={iou}, tta={augment})")
    print(f"{'=' * 60}")
    print(f"mAP@0.5:      {results.box.map50:.4f}")
    print(f"mAP@0.5:0.95: {results.box.map:.4f}")

    print("\nPer-class AP@0.5:")
    for i, ap in enumerate(results.box.ap50):
        name = CLASS_NAMES[i] if i < len(CLASS_NAMES) else f"class_{i}"
        print(f"  [{i}] {name:25s}: {ap:.4f}")

    print("\n⚠ Classes to watch (AP < 0.3):")
    any_weak = False
    for i, ap in enumerate(results.box.ap50):
        if ap < 0.3:
            name = CLASS_NAMES[i] if i < len(CLASS_NAMES) else f"class_{i}"
            print(f"  [{i}] {name}: {ap:.4f}")
            any_weak = True
    if not any_weak:
        print("  (none)")

    return {
        "map50": float(results.box.map50),
        "map": float(results.box.map),
        "per_class_ap50": {CLASS_NAMES[i]: float(ap) for i, ap in enumerate(results.box.ap50)},
    }
