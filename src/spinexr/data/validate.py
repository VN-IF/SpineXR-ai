"""Validate the processed YOLO dataset for correctness.

Checks:
1. Every image has a corresponding label file
2. Every label file has a corresponding image
3. Label coordinates are in [0, 1]
4. Class IDs are valid (0-6)
5. No degenerate bboxes (zero width/height)
6. Class distribution statistics
"""

from collections import Counter
from pathlib import Path

from tqdm import tqdm

from spinexr.constants import CLASS_NAMES, NUM_CLASSES


def validate_split(
    images_dir: Path,
    labels_dir: Path,
    split_name: str,
    labels_required: bool = True,
) -> bool:
    """Validate a single split (train/val/test).

    Args:
        images_dir: Directory containing .jpg images.
        labels_dir: Directory containing .txt YOLO labels.
        split_name: Name of the split (for reporting).
        labels_required: If False, missing labels are allowed (e.g. VinDr test
            split, whose ground truth is intentionally withheld).

    Returns:
        True if all checks pass, False otherwise.
    """
    errors: list[str] = []
    warnings: list[str] = []

    image_files = {p.stem for p in images_dir.glob("*.jpg")}
    label_files = {p.stem for p in labels_dir.glob("*.txt")}

    # Check 1: Every image has a label (skipped for label-less splits)
    if labels_required:
        missing_labels = image_files - label_files
        if missing_labels:
            errors.append(f"{len(missing_labels)} images without label files")

    # Check 2: Every label has an image
    orphan_labels = label_files - image_files
    if orphan_labels:
        warnings.append(f"{len(orphan_labels)} label files without images")

    # Check 3-5: Validate label contents
    class_counts: Counter[int] = Counter()
    empty_labels = 0
    total_bboxes = 0

    label_paths = sorted(labels_dir.glob("*.txt"))
    for label_path in tqdm(label_paths, desc=f"Checking {split_name}", unit="file"):
        content = label_path.read_text().strip()
        if not content:
            empty_labels += 1
            continue

        for line_num, line in enumerate(content.split("\n"), 1):
            parts = line.strip().split()
            if len(parts) != 5:
                errors.append(f"{label_path.name}:{line_num} - Expected 5 values, got {len(parts)}")
                continue

            try:
                class_id = int(parts[0])
                x_center, y_center, w, h = map(float, parts[1:])
            except ValueError:
                errors.append(f"{label_path.name}:{line_num} - Invalid numeric values")
                continue

            # Class ID check
            if class_id < 0 or class_id >= NUM_CLASSES:
                errors.append(f"{label_path.name}:{line_num} - Invalid class_id {class_id}")

            # Coordinate range check
            for name, val in [("x_center", x_center), ("y_center", y_center), ("w", w), ("h", h)]:
                if val < 0.0 or val > 1.0:
                    errors.append(f"{label_path.name}:{line_num} - {name}={val:.4f} out of [0,1]")

            # Degenerate bbox check
            if w < 1e-6 or h < 1e-6:
                warnings.append(
                    f"{label_path.name}:{line_num} - Degenerate bbox (w={w:.6f}, h={h:.6f})"
                )

            class_counts[class_id] += 1
            total_bboxes += 1

    # Report
    print(f"\n{'='*50}")
    print(f"Validation: {split_name}")
    print(f"{'='*50}")
    print(f"Images: {len(image_files)}")
    print(f"Labels: {len(label_files)} ({empty_labels} empty / negative samples)")
    print(f"Total bboxes: {total_bboxes}")

    if class_counts:
        print("\nClass distribution:")
        for cls_id in sorted(class_counts.keys()):
            name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"unknown_{cls_id}"
            count = class_counts[cls_id]
            pct = count / total_bboxes * 100
            print(f"  [{cls_id}] {name:25s}: {count:6d} ({pct:5.1f}%)")

    if warnings:
        print(f"\n⚠ {len(warnings)} warnings:")
        for w in warnings[:5]:
            print(f"  {w}")

    if errors:
        print(f"\n✗ {len(errors)} errors:")
        for e in errors[:10]:
            print(f"  {e}")
        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more")
        return False

    print("\n✓ All checks passed!")
    return True


def validate_dataset(processed_dir: Path) -> bool:
    """Validate the entire processed dataset.

    The VinDr-SpineXR test split has no ground-truth labels (withheld by the
    benchmark), so missing labels there are not treated as errors.
    """
    all_pass = True
    for split_name in ["train", "val", "test"]:
        images_dir = processed_dir / "images" / split_name
        labels_dir = processed_dir / "labels" / split_name
        if not images_dir.exists():
            print(f"Skipping {split_name} (not found)")
            continue
        labels_required = split_name != "test"
        if not validate_split(images_dir, labels_dir, split_name, labels_required):
            all_pass = False
    return all_pass
