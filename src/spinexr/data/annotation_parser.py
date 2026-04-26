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

from pathlib import Path

import pandas as pd
from tqdm import tqdm

from spinexr.constants import LESION_CLASSES


def vindr_to_yolo(
    row: pd.Series,
    img_width: int,
    img_height: int,
) -> str | None:
    """Convert a single VinDr annotation row to a YOLO label line.

    Returns:
        YOLO format string "class_id x_center y_center w h" or None for "No finding".
    """
    lesion_type = row["lesion_type"]
    if lesion_type == "No finding" or lesion_type not in LESION_CLASSES:
        return None

    class_id = LESION_CLASSES[lesion_type]
    xmin, ymin, xmax, ymax = row["xmin"], row["ymin"], row["xmax"], row["ymax"]

    # Skip invalid bboxes
    if pd.isna(xmin) or pd.isna(ymin) or pd.isna(xmax) or pd.isna(ymax):
        return None

    x_center = (xmin + xmax) / (2.0 * img_width)
    y_center = (ymin + ymax) / (2.0 * img_height)
    w = (xmax - xmin) / img_width
    h = (ymax - ymin) / img_height

    # Clamp to [0, 1]
    x_center = max(0.0, min(1.0, x_center))
    y_center = max(0.0, min(1.0, y_center))
    w = max(0.0, min(1.0, w))
    h = max(0.0, min(1.0, h))

    # Skip degenerate bboxes
    if w < 1e-6 or h < 1e-6:
        return None

    return f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}"


def generate_yolo_labels(
    annotations: pd.DataFrame,
    metadata: pd.DataFrame,
    output_dir: Path,
) -> dict[str, int]:
    """Generate YOLO .txt label files from normalized annotations.

    Args:
        annotations: Normalized annotations DataFrame.
        metadata: Image metadata DataFrame with columns [image_id, orig_width, orig_height].
        output_dir: Directory to write .txt label files.

    Returns:
        Stats dict with counts of generated labels.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build dimension lookup
    dims = {
        row["image_id"]: (int(row["orig_width"]), int(row["orig_height"]))
        for _, row in metadata.iterrows()
    }

    # Group annotations by image
    grouped = annotations.groupby("image_id")
    all_image_ids = set(metadata["image_id"].unique())
    annotated_image_ids = set(annotations["image_id"].unique())

    stats = {"total": 0, "with_lesions": 0, "empty": 0, "skipped_no_dims": 0}

    for image_id in tqdm(all_image_ids, desc="Generating YOLO labels"):
        if image_id not in dims:
            stats["skipped_no_dims"] += 1
            continue

        img_w, img_h = dims[image_id]
        label_path = output_dir / f"{image_id}.txt"

        if image_id in annotated_image_ids:
            group = grouped.get_group(image_id)
            lines = []
            for _, row in group.iterrows():
                line = vindr_to_yolo(row, img_w, img_h)
                if line is not None:
                    lines.append(line)

            label_path.write_text("\n".join(lines) + "\n" if lines else "")
            if lines:
                stats["with_lesions"] += 1
            else:
                stats["empty"] += 1
        else:
            # Image exists but has no annotations -> empty label (negative sample)
            label_path.write_text("")
            stats["empty"] += 1

        stats["total"] += 1

    print(f"✓ Generated {stats['total']} label files:")
    print(f"  With lesions: {stats['with_lesions']}")
    print(f"  Empty (negative samples): {stats['empty']}")
    if stats["skipped_no_dims"]:
        print(f"  ⚠ Skipped (no dimensions): {stats['skipped_no_dims']}")

    return stats
