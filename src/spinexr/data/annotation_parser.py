"""Convert VinDr-SpineXR annotations to YOLO format.

VinDr format: (xmin, ymin, xmax, ymax) in absolute pixel coordinates.
YOLO format:  (class_id, x_center, y_center, width, height) normalized to [0, 1].

Conversion formula (given original image dimensions W x H):
    x_center = (xmin + xmax) / (2 * W)
    y_center = (ymin + ymax) / (2 * H)
    width    = (xmax - xmin) / W
    height   = (ymax - ymin) / H

CRITICAL: Normalization uses ORIGINAL DICOM dimensions, not resized dimensions.
The normalized coordinates remain valid regardless of image resize.
"""

import csv
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from spinexr.constants import LESION_CLASSES


def vindr_to_yolo(
    row: pd.Series,
    img_width: int,
    img_height: int,
    resize_scale: float = 1.0,
    min_resized_px: float = 0.0,
) -> tuple[str | None, str | None]:
    """Convert a single VinDr annotation row to a YOLO label line.

    `resize_scale` and `min_resized_px` together gate an OPTIONAL sub-pixel
    filter (EDA §5.1 / §5.2): a bbox whose shorter side is below
    `min_resized_px` after the same resize used in `make convert` would
    not bind to YOLOv8's stride-8 anchors. Default is 0 (filter disabled)
    because (a) the filter is applied uniformly to train AND val labels,
    which would inflate val mAP by hiding hard cases; (b) `multi_scale=true`
    in training already varies image scale 0.5-1.5×, so a static threshold
    cannot meaningfully gate sub-pixel behaviour. Pass min_resized_px > 0
    to enable for offline experiments only.

    Returns:
        (line, error). Exactly one of three shapes:
        - (yolo_string, None): successful conversion.
        - (None, None): silent skip — "No finding" row, no bbox to emit.
        - (None, "<reason>"): bbox is invalid OR was filtered. Caller can
          distinguish the two by the "filter:" prefix on filtered reasons.
    """
    lesion_type = row["lesion_type"]
    if lesion_type == "No finding":
        return None, None  # silent: not an error, just no bbox to emit

    if lesion_type not in LESION_CLASSES:
        return None, f"unknown lesion class: {lesion_type!r}"

    class_id = LESION_CLASSES[lesion_type]
    xmin, ymin, xmax, ymax = row["xmin"], row["ymin"], row["xmax"], row["ymax"]

    if any(pd.isna(v) for v in (xmin, ymin, xmax, ymax)):
        return None, "NaN coordinate(s)"

    if xmax <= xmin or ymax <= ymin:
        return None, f"degenerate bbox: ({xmin},{ymin})-({xmax},{ymax})"

    if min_resized_px > 0 and resize_scale > 0:
        shorter_resized = min(xmax - xmin, ymax - ymin) * resize_scale
        if shorter_resized < min_resized_px:
            return (
                None,
                f"filter: sub-pixel after resize ({shorter_resized:.2f} px < {min_resized_px})",
            )

    x_center = (xmin + xmax) / (2.0 * img_width)
    y_center = (ymin + ymax) / (2.0 * img_height)
    w = (xmax - xmin) / img_width
    h = (ymax - ymin) / img_height

    # Clamp to [0, 1]; tiny float overshoot at boundaries is fine to swallow.
    x_center = max(0.0, min(1.0, x_center))
    y_center = max(0.0, min(1.0, y_center))
    w = max(0.0, min(1.0, w))
    h = max(0.0, min(1.0, h))

    if w < 1e-6 or h < 1e-6:
        return None, f"degenerate after clamp: w={w:.6f}, h={h:.6f}"

    return f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}", None


def generate_yolo_labels(
    annotations: pd.DataFrame,
    metadata: pd.DataFrame,
    output_dir: Path,
    errors_path: Path | None = None,
    min_resized_px: float = 0.0,
) -> dict[str, int]:
    """Generate YOLO .txt label files from normalized annotations.

    Args:
        annotations: Normalized annotations DataFrame.
        metadata: Image metadata DataFrame with columns [image_id, orig_width, orig_height].
        output_dir: Directory to write .txt label files.
        errors_path: If set, write a CSV of invalid bboxes to this path
            (schema: image_id,lesion_type,reason). On a clean run with no
            errors, a stale errors_path file is deleted so absence is visible.

    Returns:
        Stats dict: total, with_lesions, empty, skipped_no_dims, errors.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    has_resize_dims = {"new_width", "new_height"}.issubset(metadata.columns)
    dims: dict[str, tuple[int, int, float]] = {}
    for _, row in metadata.iterrows():
        ow, oh = int(row["orig_width"]), int(row["orig_height"])
        if has_resize_dims:
            nw, nh = int(row["new_width"]), int(row["new_height"])
            scale = max(nw, nh) / max(ow, oh) if max(ow, oh) > 0 else 1.0
        else:
            scale = 1.0  # no metadata.new_* → treat as identity (filter still works on orig px)
        dims[row["image_id"]] = (ow, oh, scale)

    grouped = annotations.groupby("image_id")
    all_image_ids = set(metadata["image_id"].unique())
    annotated_image_ids = set(annotations["image_id"].unique())

    stats = {
        "total": 0,
        "with_lesions": 0,
        "empty": 0,
        "skipped_no_dims": 0,
        "errors": 0,
        "filtered_subpixel": 0,
    }
    errors: list[tuple[str, str, str]] = []  # (image_id, lesion_type, reason)

    for image_id in tqdm(all_image_ids, desc="Generating YOLO labels"):
        if image_id not in dims:
            stats["skipped_no_dims"] += 1
            continue

        img_w, img_h, scale = dims[image_id]
        label_path = output_dir / f"{image_id}.txt"

        if image_id in annotated_image_ids:
            group = grouped.get_group(image_id)
            lines = []
            for _, row in group.iterrows():
                line, error = vindr_to_yolo(
                    row, img_w, img_h, resize_scale=scale, min_resized_px=min_resized_px
                )
                if error is not None:
                    if error.startswith("filter:"):
                        stats["filtered_subpixel"] += 1
                    else:
                        errors.append((image_id, str(row.get("lesion_type", "")), error))
                if line is not None:
                    lines.append(line)

            label_path.write_text("\n".join(lines) + "\n" if lines else "")
            if lines:
                stats["with_lesions"] += 1
            else:
                stats["empty"] += 1
        else:
            label_path.write_text("")
            stats["empty"] += 1

        stats["total"] += 1

    stats["errors"] = len(errors)

    if errors_path is not None:
        if errors:
            errors_path.parent.mkdir(parents=True, exist_ok=True)
            with open(errors_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["image_id", "lesion_type", "reason"])
                writer.writerows(errors)
        elif errors_path.exists():
            errors_path.unlink()

    print(f"✓ Generated {stats['total']} label files:")
    print(f"  With lesions: {stats['with_lesions']}")
    print(f"  Empty (negative samples): {stats['empty']}")
    if stats["skipped_no_dims"]:
        print(f"  ⚠ Skipped (no dimensions): {stats['skipped_no_dims']}")
    if stats["filtered_subpixel"]:
        print(f"  Filtered (sub-pixel after resize): {stats['filtered_subpixel']}")
    if errors:
        log_hint = f" (log: {errors_path})" if errors_path is not None else ""
        print(f"  ⚠ Invalid bboxes: {len(errors)}{log_hint}")
        for image_id, lesion_type, reason in errors[:5]:
            print(f"    {image_id} [{lesion_type}]: {reason}")
        if len(errors) > 5:
            print(f"    ... and {len(errors) - 5} more")

    return stats
