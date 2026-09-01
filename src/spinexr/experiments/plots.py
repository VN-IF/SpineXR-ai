"""Qualitative overlays and aggregate charts.

The overlays draw ground truth and predictions onto real X-rays, which makes
them the most useful analysis artefact in a medical imaging project AND the
one file type that must never reach git: the dataset is under the PhysioNet
Restricted Health Data License.

The invariant is enforced here, where the pixels are written, rather than by a
test asserting that some PNG elsewhere "did not come from patient data" — a
claim no test can actually verify, and whose passing tick would only stop
people thinking about a licence breach that git would remember forever.

Aggregate charts go the other way: they are the only images allowed into git,
and a matching guard keeps them in plots/.
"""

import random
from pathlib import Path

import cv2

from spinexr.constants import CLASS_NAMES

QUALITATIVE_DIRNAME = "qualitative"
PLOTS_DIRNAME = "plots"

# matplotlib stamps a Software tag into PNG metadata by default, so redrawing
# unchanged data yields a different file and git gains a new binary blob for an
# identical-looking image. Suppressing it makes a redraw a no-op in the index.
_DETERMINISTIC = {"Software": None}


class QualitativeDestinationError(ValueError):
    """Raised when an overlay would be written outside a qualitative/ directory."""


class PlotDestinationError(ValueError):
    """Raised when a chart would be written outside a plots/ directory."""


def _assert_qualitative(output_dir: Path) -> None:
    if Path(output_dir).name != QUALITATIVE_DIRNAME:
        raise QualitativeDestinationError(
            f"Refusing to write patient-pixel overlays to {output_dir}. They may "
            f"only go into a directory named {QUALITATIVE_DIRNAME!r}, which is "
            "gitignored. plots/ is git-tracked and is for aggregate charts only."
        )


def _assert_plots(output_dir: Path) -> None:
    if Path(output_dir).name != PLOTS_DIRNAME:
        raise PlotDestinationError(
            f"Refusing to write charts to {output_dir}. Aggregate charts belong in "
            f"a directory named {PLOTS_DIRNAME!r}, which is git-tracked; anything "
            "containing patient pixels belongs in qualitative/."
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


# ---------------------------------------------------------------------------
# Aggregate charts — the only images that may enter git.
#
# The convergence chart exists because the design spec sent loss and val curves
# to Weights & Biases, and W&B is not wired here: PR 1 removed the only wandb
# import along with src/spinexr/training/. Rather than add an external service
# and an account requirement for a five-person team working on restricted data,
# the curve is drawn from train_metrics.jsonl, which already holds the numbers.
# ---------------------------------------------------------------------------


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _save(fig, path: Path) -> Path:
    fig.savefig(path, dpi=110, bbox_inches="tight", metadata=_DETERMINISTIC)
    return path


def _confusion_chart(plt, metrics: dict, out: Path) -> Path | None:
    confusion = metrics.get("confusion")
    if not confusion:
        return None
    axes, matrix = confusion["axes"], confusion["matrix"]

    fig, ax = plt.subplots(figsize=(1.1 * len(axes) + 2, 1.0 * len(axes) + 1.5))
    ax.imshow([[float(v) for v in row] for row in matrix], cmap="Blues")
    ax.set_xticks(range(len(axes)), axes, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(axes)), axes, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("ground truth")
    ax.set_title(f"Confusion @ conf={confusion.get('conf', '?')}", fontsize=9)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, str(value), ha="center", va="center", fontsize=7)
    result = _save(fig, out / "confusion_matrix.png")
    plt.close(fig)
    return result


def _per_class_chart(plt, metrics: dict, out: Path) -> Path | None:
    per_class = metrics.get("per_class")
    if not per_class:
        return None
    # Ordered by support, so the eye reads the imbalance and the scores at the
    # same time. The head class carrying global mAP alone is the story here.
    items = sorted(per_class.items(), key=lambda kv: -kv[1].get("gt_count", 0))
    names = [n for n, _ in items]
    values = [row.get("ap50", 0.0) for _, row in items]
    counts = [row.get("gt_count", 0) for _, row in items]

    fig, ax = plt.subplots(figsize=(7, 0.45 * len(names) + 1.5))
    ax.barh(range(len(names)), values, color="#4878a8")
    labels = [f"{n}  (n={c})" for n, c in zip(names, counts, strict=True)]
    ax.set_yticks(range(len(names)), labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("AP@0.5")
    ax.set_title("Per-class AP@0.5, ordered by support", fontsize=9)
    result = _save(fig, out / "per_class_ap50.png")
    plt.close(fig)
    return result


def _convergence_chart(plt, train_metrics: list[dict], out: Path) -> Path | None:
    if not train_metrics:
        return None
    epochs = [e.get("epoch", i) for i, e in enumerate(train_metrics)]
    val = [e.get("val_map50", 0.0) for e in train_metrics]

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(epochs, val, marker="o", markersize=3, color="#4878a8", label="val mAP@0.5")
    ax.set_xlabel("epoch")
    ax.set_ylabel("val mAP@0.5 (framework's own)")

    loss_names = sorted({k for e in train_metrics for k in (e.get("losses") or {})})
    if loss_names:
        twin = ax.twinx()
        for name in loss_names:
            series = [(e.get("losses") or {}).get(name, float("nan")) for e in train_metrics]
            twin.plot(epochs, series, linewidth=1, alpha=0.6, label=name)
        twin.set_ylabel("loss")
        twin.legend(fontsize=7, loc="upper right")

    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Convergence — diagnosis only, never a citable number", fontsize=9)
    result = _save(fig, out / "convergence.png")
    plt.close(fig)
    return result


def save_aggregate_plots(output_dir: Path, metrics: dict, train_metrics: list[dict]) -> list[Path]:
    """Write the run's aggregate charts. Returns what was actually drawn.

    Charts are skipped rather than faked when their input is missing. A failed
    run still gets a REPORT.md that links here, and a chart showing zeros for
    data that was never measured is a worse lie than an absent one.
    """
    _assert_plots(output_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plt = _pyplot()

    drawn = [
        _confusion_chart(plt, metrics, output_dir),
        _per_class_chart(plt, metrics, output_dir),
        _convergence_chart(plt, train_metrics, output_dir),
    ]
    return [p for p in drawn if p is not None]
