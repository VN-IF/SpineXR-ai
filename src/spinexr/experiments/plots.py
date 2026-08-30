"""Qualitative overlays.

The overlays draw ground truth and predictions onto real X-rays, which makes
them the most useful analysis artefact in a medical imaging project AND the
one file type that must never reach git: the dataset is under the PhysioNet
Restricted Health Data License.

The invariant is enforced here, where the pixels are written, rather than by
a test asserting that some PNG elsewhere "did not come from patient data" —
a claim no test can actually verify, and whose passing tick would only stop
people thinking about a licence breach that git would remember forever.

Aggregate charts (confusion matrix, per-class AP) arrive in PR 2 and go to
plots/, which is git-tracked precisely because it never contains pixels.
"""

import random
from pathlib import Path

import cv2

from spinexr.constants import CLASS_NAMES

QUALITATIVE_DIRNAME = "qualitative"


class QualitativeDestinationError(ValueError):
    """Raised when an overlay would be written outside a qualitative/ directory."""


def _assert_qualitative(output_dir: Path) -> None:
    if Path(output_dir).name != QUALITATIVE_DIRNAME:
        raise QualitativeDestinationError(
            f"Refusing to write patient-pixel overlays to {output_dir}. They may "
            f"only go into a directory named {QUALITATIVE_DIRNAME!r}, which is "
            "gitignored. plots/ is git-tracked and is for aggregate charts only."
        )


def _draw_boxes(img, boxes_xyxy, labels, color, label_below: bool = False) -> None:
    """In-place draw rectangles and labels on `img`."""
    height = img.shape[0]
    for (x1, y1, x2, y2), label in zip(boxes_xyxy, labels, strict=False):
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        text_y = min(y2 + 15, height - 5) if label_below else max(y1 - 5, 12)
        cv2.putText(img, label, (x1, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def _read_gt_boxes(label_path: Path, img_w: int, img_h: int):
    if not label_path.exists():
        return [], []
    boxes, labels = [], []
    for raw in label_path.read_text().splitlines():
        parts = raw.split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        cx, cy, bw, bh = (float(x) for x in parts[1:5])
        boxes.append(
            (
                int((cx - bw / 2) * img_w),
                int((cy - bh / 2) * img_h),
                int((cx + bw / 2) * img_w),
                int((cy + bh / 2) * img_h),
            )
        )
        labels.append(f"GT:{CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else cid}")
    return boxes, labels


def save_qualitative_samples(
    weights_path: Path,
    data_root: Path,
    split_file: Path,
    output_dir: Path,
    n_samples: int = 10,
    conf: float = 0.25,
    seed: int = 42,
) -> list[Path]:
    """Draw ground truth (green) and predictions (red) for N sampled images.

    conf defaults to 0.25 rather than the evaluation threshold of 0.001: at
    eval-grade confidence every image is saturated with unreadable
    low-confidence boxes. That is a legibility choice, not a metric choice —
    nothing produced here goes near a comparison table.
    """
    _assert_qualitative(output_dir)

    split_file = Path(split_file)
    if not split_file.exists():
        return []
    image_rels = [line.strip() for line in split_file.read_text().splitlines() if line.strip()]
    if not image_rels:
        return []

    from ultralytics import YOLO

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    chosen = random.Random(seed).sample(image_rels, min(n_samples, len(image_rels)))
    model = YOLO(str(weights_path))
    saved: list[Path] = []

    for image_rel in chosen:
        img_path = Path(data_root) / image_rel
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        height, width = img.shape[:2]

        label_path = Path(data_root) / (
            image_rel.replace("/images/", "/labels/", 1).rsplit(".", 1)[0] + ".txt"
        )
        gt_boxes, gt_labels = _read_gt_boxes(label_path, width, height)
        _draw_boxes(img, gt_boxes, gt_labels, color=(0, 200, 0))

        prediction = model.predict(str(img_path), conf=conf, verbose=False)[0]
        boxes, labels = [], []
        for box in prediction.boxes:
            boxes.append(tuple(int(v) for v in box.xyxy[0].tolist()))
            cid = int(box.cls[0].item())
            name = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else cid
            labels.append(f"P:{name} {float(box.conf[0].item()):.2f}")
        _draw_boxes(img, boxes, labels, color=(0, 0, 220), label_below=True)

        out = output_dir / img_path.name
        cv2.imwrite(str(out), img)
        saved.append(out)

    return saved
