"""Ultralytics adapter — covers both YOLO and RT-DETR.

Coordinate space: `results.boxes.xyxy` is already scaled back to the source
image's pixel space by ultralytics, so no letterbox correction is needed
here. The mmdet and hf adapters will need one; keeping this note beside the
code is what stops someone "fixing" the absence later.
"""

import json
import logging
from pathlib import Path

from spinexr.experiments import PROTOCOL
from spinexr.experiments.adapters import register
from spinexr.experiments.coco import image_id_for


def make_metrics_callback(log_path: Path):
    """Return an on_fit_epoch_end callback writing one JSON line per epoch.

    `epoch` and `val_map50` are mandatory. The convergence rules read exactly
    those two fields, and an adapter that named them differently would make
    those rules silently never fire — a report that looks complete and checks
    nothing. `losses` is free-form: every framework names its losses
    differently and nothing downstream depends on the names.

    val_map50 here is the FRAMEWORK's own number, for convergence diagnosis
    and curves only. It must never appear in a comparison table or be quoted
    anywhere — every published figure comes from evaluate.py.
    """

    def _on_fit_epoch_end(trainer) -> None:
        try:
            losses: dict[str, float] = {}
            tloss = getattr(trainer, "tloss", None)
            if tloss is not None:
                values = tloss.tolist() if hasattr(tloss, "tolist") else list(tloss)
                names = list(getattr(trainer, "loss_names", []))
                losses = {n: round(float(v), 6) for n, v in zip(names, values, strict=False)}

            metrics = getattr(trainer, "metrics", {}) or {}
            entry = {
                "epoch": int(getattr(trainer, "epoch", -1)),
                "val_map50": round(float(metrics.get("metrics/mAP50(B)", 0.0)), 6),
                "losses": losses,
            }
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception:  # noqa: BLE001 - never kill a multi-hour run over a log line
            logging.warning("train_metrics write failed", exc_info=True)

    return _on_fit_epoch_end


def _model_class(arch: str):
    """RT-DETR and YOLO share the .train()/.predict() API; pick by arch name."""
    from ultralytics import RTDETR, YOLO

    return RTDETR if str(arch).lower().startswith("rtdetr") else YOLO


def limited_data_yaml(data_ns: dict, run) -> Path:
    """Return the dataset YAML to train on, honouring `data.limit_train_images`.

    `limit_train_images` is ours, not an ultralytics argument, so it cannot
    simply be forwarded — it has to become a real, smaller split. Without this
    the smoke config would silently train on all 6720 images and take hours
    instead of minutes, while still reporting success.

    The truncated split and its YAML are written inside the run's framework/
    directory, so the run stays self-describing and nothing leaks into
    data/splits/.
    """
    import yaml

    source_yaml = Path(data_ns["yaml"])
    limit = data_ns.get("limit_train_images")
    if not limit:
        return source_yaml

    spec = yaml.safe_load(source_yaml.read_text())
    data_root = (source_yaml.parent / spec.get("path", ".")).resolve()
    train_rel = spec["train"]

    lines = [ln for ln in (data_root / train_rel).read_text().splitlines() if ln.strip()]
    subset_dir = run.framework_dir / "subset"
    subset_dir.mkdir(parents=True, exist_ok=True)
    subset_txt = subset_dir / "train_subset.txt"
    subset_txt.write_text("\n".join(lines[:limit]) + "\n")

    spec["path"] = str(data_root)
    spec["train"] = str(subset_txt)
    out = subset_dir / "data.yaml"
    out.write_text(yaml.safe_dump(spec, sort_keys=False))
    return out


@register("ultralytics")
class UltralyticsAdapter:
    framework = "ultralytics"

    def fit(self, cfg: dict, run) -> None:
        arch = cfg["model"]["arch"]
        data_ns = cfg["data"]
        data_yaml = limited_data_yaml(data_ns, run)

        model = _model_class(arch)(arch)
        model.add_callback("on_fit_epoch_end", make_metrics_callback(run.train_metrics_path))
        model.train(
            data=str(data_yaml),
            imgsz=data_ns.get("imgsz", 1024),
            cache=data_ns.get("cache", False),
            workers=data_ns.get("workers", 8),
            project=str(run.framework_dir),
            name="train",
            exist_ok=True,
            **cfg["train"],
        )
        # Copy the checkpoint out of the framework's own directory so the run
        # folder stays self-describing even if ultralytics changes its layout.
        best = run.framework_dir / "train" / "weights" / "best.pt"
        if best.exists():
            run.weights_dir.mkdir(parents=True, exist_ok=True)
            (run.weights_dir / "best.pt").write_bytes(best.read_bytes())

    def predict(self, cfg: dict, run, split: str) -> Path:
        """Run inference over `split` and write COCO detections. No metrics."""
        data_root = Path(cfg["data"]["root"])
        split_file = data_root / "splits" / f"{split}.txt"
        image_rels = sorted(
            {line.strip() for line in split_file.read_text().splitlines() if line.strip()}
        )

        model = _model_class(cfg["model"]["arch"])(str(run.weights_dir / "best.pt"))
        detections: list[dict] = []

        for image_rel in image_rels:
            result = model.predict(
                str(data_root / image_rel),
                conf=PROTOCOL["score_threshold"],
                max_det=int(PROTOCOL["max_det"]),
                verbose=False,
            )[0]
            img_id = image_id_for(image_rel)
            for box in result.boxes:
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                detections.append(
                    {
                        "image_id": img_id,
                        "category_id": int(box.cls[0].item()),
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": float(box.conf[0].item()),
                    }
                )

        out = run.eval_dir / f"{split}_predictions.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(detections))
        return out
