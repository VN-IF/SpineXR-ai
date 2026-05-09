"""Validate the dataset for YOLO training readiness.

Reads `data/splits/{train,val,test}.txt` (path-list format) plus
`data/splits/split_info.json` and checks:

1. No image path appears in more than one split (leakage check).
2. No study_id appears in more than one split (patient-level leakage).
3. Every image listed in a split exists on disk.
4. Every image has a corresponding label file (path derived by
   `images/` -> `labels/` and `.jpg` -> `.txt`).
5. Label coordinates are in [0, 1], class IDs are valid, no degenerate bboxes.
6. Class distribution per split.
7. Every image is readable and has non-zero dimensions.
"""

import json
from collections import Counter
from pathlib import Path

import cv2
from tqdm import tqdm

from spinexr.constants import CLASS_NAMES, NUM_CLASSES


def _read_split_txt(split_txt: Path) -> list[str]:
    """Read a split text file and return non-empty trimmed image paths."""
    if not split_txt.exists():
        return []
    return [line.strip() for line in split_txt.read_text().splitlines() if line.strip()]


def _label_path_for(image_rel_path: str, data_root: Path) -> Path:
    """Derive the YOLO label path from an image path (mirrors YOLOv8 convention)."""
    label_rel = image_rel_path.replace("/images/", "/labels/", 1).rsplit(".", 1)[0] + ".txt"
    return data_root / label_rel


def _check_image_readable(image_path: Path) -> str | None:
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return "unreadable image (cv2.imread returned None)"
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return f"zero-sized image ({w}x{h})"
    return None


def check_no_leakage(splits_dir: Path) -> bool:
    """Assert no image path or study_id appears in more than one split."""
    print(f"\n{'=' * 50}\nLeakage checks\n{'=' * 50}")
    errors: list[str] = []

    paths_by_split = {
        split: set(_read_split_txt(splits_dir / f"{split}.txt"))
        for split in ("train", "val", "test")
    }
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = paths_by_split[a] & paths_by_split[b]
        if overlap:
            errors.append(f"{len(overlap)} image path(s) appear in both {a} and {b}")

    info_path = splits_dir / "split_info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text())
        studies = {split: set(info["studies"].get(split, [])) for split in ("train", "val", "test")}
        for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
            overlap = studies[a] & studies[b]
            if overlap:
                errors.append(f"{len(overlap)} study_id(s) appear in both {a} and {b}")
    else:
        print(f"⚠ {info_path} not found — skipping study-level leakage check")

    if errors:
        print(f"\n✗ {len(errors)} leakage error(s):")
        for e in errors:
            print(f"  {e}")
        return False

    print("✓ No image-path or study_id leakage between train/val/test")
    return True


def validate_split(split_txt: Path, data_root: Path, split_name: str) -> bool:
    """Validate a single split (train/val/test)."""
    image_rel_paths = _read_split_txt(split_txt)
    if not image_rel_paths:
        print(f"\n✗ {split_txt} is missing or empty")
        return False

    errors: list[str] = []
    unreadable_images: dict[str, str] = {}
    # Cache decode results since train.txt can include duplicates from oversampling.
    decode_cache: dict[str, str | None] = {}
    class_counts: Counter[int] = Counter()
    empty_labels = 0
    total_bboxes = 0
    missing_images = 0
    missing_labels = 0

    for image_rel in tqdm(image_rel_paths, desc=f"Checking {split_name}", unit="file"):
        image_path = data_root / image_rel
        if not image_path.exists():
            missing_images += 1
            continue

        if image_rel not in decode_cache:
            decode_cache[image_rel] = _check_image_readable(image_path)
        decode_error = decode_cache[image_rel]
        if decode_error:
            unreadable_images.setdefault(image_rel, decode_error)
            continue

        label_path = _label_path_for(image_rel, data_root)
        if not label_path.exists():
            missing_labels += 1
            continue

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

            if class_id < 0 or class_id >= NUM_CLASSES:
                errors.append(f"{label_path.name}:{line_num} - Invalid class_id {class_id}")
            for name, val in [("x_center", x_center), ("y_center", y_center), ("w", w), ("h", h)]:
                if val < 0.0 or val > 1.0:
                    errors.append(f"{label_path.name}:{line_num} - {name}={val:.4f} out of [0,1]")
            if w < 1e-6 or h < 1e-6:
                # Promoted from warning to error: ultralytics turns these into
                # NaN box loss at training time, which silently destabilises the
                # whole run. Better to fail validation.
                errors.append(
                    f"{label_path.name}:{line_num} - Degenerate bbox (w={w:.6f}, h={h:.6f})"
                )
                continue

            class_counts[class_id] += 1
            total_bboxes += 1

    if missing_images:
        errors.append(f"{missing_images} image(s) listed in split but missing on disk")
    if missing_labels:
        errors.append(f"{missing_labels} image(s) without a corresponding label file")
    if unreadable_images:
        sample = ", ".join([f"{p} [{reason}]" for p, reason in list(unreadable_images.items())[:5]])
        errors.append(f"{len(unreadable_images)} unreadable image(s) (first 5): {sample}")

    n_studies = _study_count_from_split_info(split_txt.parent / "split_info.json", split_name)

    print(f"\n{'=' * 50}\nValidation: {split_name}\n{'=' * 50}")
    print(f"Images: {len(image_rel_paths)}")
    if n_studies is not None:
        print(f"Studies (patient proxy): {n_studies}")
    print(f"Empty labels (negative samples): {empty_labels}")
    print(f"Total bboxes: {total_bboxes}")

    if class_counts:
        print("\nClass distribution:")
        for cls_id in sorted(class_counts.keys()):
            name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"unknown_{cls_id}"
            count = class_counts[cls_id]
            pct = count / total_bboxes * 100
            print(f"  [{cls_id}] {name:25s}: {count:6d} ({pct:5.1f}%)")

    if errors:
        print(f"\n✗ {len(errors)} errors:")
        for e in errors[:10]:
            print(f"  {e}")
        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more")
        return False

    print("\n✓ All checks passed!")
    return True


def _study_count_from_split_info(info_path: Path, split_name: str) -> int | None:
    if not info_path.exists():
        return None
    info = json.loads(info_path.read_text())
    return info.get("n_studies", {}).get(split_name)


def validate_dataset(data_root: Path) -> bool:
    """Validate the full dataset: leakage check + each split."""
    splits_dir = data_root / "splits"
    if not splits_dir.exists():
        print(f"✗ {splits_dir} not found. Run 'make split' first.")
        return False

    all_pass = check_no_leakage(splits_dir)
    for split_name in ("train", "val", "test"):
        split_txt = splits_dir / f"{split_name}.txt"
        if not split_txt.exists():
            print(f"⚠ {split_txt} not found, skipping")
            continue
        if not validate_split(split_txt, data_root, split_name):
            all_pass = False
    return all_pass
