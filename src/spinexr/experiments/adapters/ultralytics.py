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

# Images per predict() call. 16 keeps the pairing loop simple and fits a T4
# at imgsz=1024 alongside the model; the win is in amortising per-call Python
# and kernel-launch overhead, which dominated at batch size 1.
PREDICT_BATCH = 16

# The one metric key the convergence rules depend on. Named in
# ultralytics DetMetrics.keys for every detection model.
MAP50_KEY = "metrics/mAP50(B)"
# What ultralytics ranks checkpoints by: `fitness` equals mAP50-95 exactly
# in 8.4.x, so this is the metric that decides which weights become
# best.pt -- and therefore which epoch the reported figures come from.
MAP50_95_KEY = "metrics/mAP50-95(B)"


def _extract_losses(trainer) -> dict[str, float]:
    """Best-effort per-loss values. Returns {} rather than raising, ever.

    `trainer.tloss` has changed shape across ultralytics versions: a tensor
    parallel to `loss_names` in 8.4.38, a mapping in 8.4.136. Iterating a
    mapping yields its keys, so the older code turned loss NAMES into the
    values it then tried to float().

    Nothing downstream reads these names, which is exactly why this is allowed
    to give up quietly — but only after `epoch` and `val_map50`, which several
    rules do read, are already safe.
    """
    try:
        tloss = getattr(trainer, "tloss", None)
        if tloss is None:
            return {}
        if isinstance(tloss, dict):
            return {str(k): round(float(v), 6) for k, v in tloss.items()}

        values = tloss.tolist() if hasattr(tloss, "tolist") else list(tloss)
        if not isinstance(values, list):  # 0-dim tensor -> a bare float
            values = [values]
        names = list(getattr(trainer, "loss_names", []))
        return {
            str(n): round(float(v), 6)
            for n, v in zip(names, values, strict=False)
            if isinstance(v, int | float)
        }
    except Exception:  # noqa: BLE001 - losses are optional; never fail the entry
        logging.debug("loss extraction failed", exc_info=True)
        return {}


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

    Exactly one line per epoch, enforced. Ultralytics fires this hook a second
    time for the final epoch during its closing validation pass, which
    produced 4 lines for a 3-epoch run. Duplicate epochs would corrupt the
    "best epoch" the convergence rules are built on, so a repeat replaces the
    previous line rather than appending — last write wins, because the later
    call carries the completed validation numbers.
    """

    warned = False

    def _on_fit_epoch_end(trainer) -> None:
        nonlocal warned
        try:
            metrics = getattr(trainer, "metrics", {}) or {}
            # A missing key would otherwise read as a perfectly plausible 0.0
            # for every epoch, and the convergence rules would draw conclusions
            # from a flat line that means "not measured". Ultralytics names this
            # key in DetMetrics.keys for every detection model, end-to-end ones
            # included, but a future adapter or architecture could differ, and
            # silence is the failure mode this project keeps paying for.
            if metrics and MAP50_KEY not in metrics and not warned:
                warned = True
                logging.warning(
                    "%s absent from trainer.metrics; val_map50 will be recorded as 0.0. "
                    "Available keys: %s",
                    MAP50_KEY,
                    sorted(metrics),
                )
            entry = {
                "epoch": int(getattr(trainer, "epoch", -1)),
                "val_map50": round(float(metrics.get(MAP50_KEY, 0.0)), 6),
                "val_map50_95": round(float(metrics.get(MAP50_95_KEY, 0.0)), 6),
                # Losses are collected separately and cannot fail this entry.
                # An earlier version built them inline, so when ultralytics
                # changed tloss to a mapping, `list(tloss)` yielded loss NAMES
                # and float('box_loss') raised -- taking the two mandatory
                # fields down with it and leaving no metrics file at all.
                # An optional field must never be able to destroy a required one.
                "losses": _extract_losses(trainer),
            }

            log_path.parent.mkdir(parents=True, exist_ok=True)
            lines = log_path.read_text().splitlines() if log_path.exists() else []
            if lines and json.loads(lines[-1]).get("epoch") == entry["epoch"]:
                lines[-1] = json.dumps(entry)
            else:
                lines.append(json.dumps(entry))
            log_path.write_text("\n".join(lines) + "\n")
        except Exception:  # noqa: BLE001 - never kill a multi-hour run over a log line
            logging.warning("train_metrics write failed", exc_info=True)

    return _on_fit_epoch_end


def _model_class(arch: str):
    """RT-DETR and YOLO share the .train()/.predict() API; pick by arch name."""
    from ultralytics import RTDETR, YOLO

    return RTDETR if str(arch).lower().startswith("rtdetr") else YOLO


def materialize_data_yaml(data_ns: dict, run) -> Path:
    """Write a run-local dataset YAML whose split files hold ABSOLUTE paths.

    Two problems are solved here, and the first one is not ours.

    Ultralytics 8.4 resolves a path-list entry by substituting the txt file's
    parent for a leading "./" and otherwise leaving the line VERBATIM, so a
    bare relative entry is resolved against the current working directory.
    The repo's splits contain lines like `interim/images/train/<hash>.jpg`
    while the images live under `data/interim/...`, so training from the repo
    root makes ultralytics discard every image as "corrupt: No such file or
    directory" -- and it does not fail, it trains on nothing and reports
    success. Rewriting the entries as absolute paths removes the dependence
    on the working directory entirely.

    The repo's own split format is deliberately left alone: coco.py, plots.py
    and the predict path all join it against a data root, where relative
    entries are correct and portable.

    Second, `data.limit_train_images` is ours rather than an ultralytics
    argument, so it cannot be forwarded — it has to become a genuinely
    smaller split. Without that the smoke config would train on all 6720
    images and take hours while still reporting success.

    Everything is written inside the run's framework/ directory, so the run
    stays self-describing and nothing leaks into data/splits/.
    """
    import yaml

    source_yaml = Path(data_ns["yaml"]).resolve()
    spec = yaml.safe_load(source_yaml.read_text())
    data_root = (source_yaml.parent / spec.get("path", ".")).resolve()

    out_dir = run.framework_dir / "dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    limit = data_ns.get("limit_train_images")

    for split in ("train", "val", "test"):
        rel = spec.get(split)
        if not rel:
            continue
        source_split = (data_root / rel).resolve()
        if not source_split.exists():
            continue

        lines = [ln.strip() for ln in source_split.read_text().splitlines() if ln.strip()]
        absolute = [str((data_root / ln).resolve()) for ln in lines]
        if split == "train" and limit:
            absolute = absolute[:limit]

        split_txt = out_dir / f"{split}.txt"
        split_txt.write_text("\n".join(absolute) + "\n")
        spec[split] = str(split_txt)

    spec["path"] = str(data_root)
    out = out_dir / "data.yaml"
    out.write_text(yaml.safe_dump(spec, sort_keys=False))
    return out


@register("ultralytics")
class UltralyticsAdapter:
    framework = "ultralytics"

    def fit(self, cfg: dict, run, resume: bool = False) -> None:
        arch = cfg["model"]["arch"]
        data_ns = cfg["data"]
        data_yaml = materialize_data_yaml(data_ns, run)

        # Resuming needs the CHECKPOINT as the model. Passing the architecture
        # with resume=True is a silent no-op: ultralytics starts from scratch,
        # burns the same hours, and reports success.
        model_source = str(run.last_checkpoint) if resume else arch
        model = _model_class(arch)(model_source)

        # Transfer pretrained weights into a custom architecture. A .yaml arch
        # is randomly initialised, and yolo11s-p2 is a custom arch, so E001's
        # freeze:10 would otherwise freeze a RANDOM backbone for 120 epochs --
        # roughly ten GPU-hours producing a number that means nothing, while
        # looking like a successful run. The old config documented this load as
        # a manual one-off and nothing performed it, which reads as handled.
        # Measured: 198/198 backbone tensors transfer.
        init_weights = cfg["model"].get("init_weights")
        if init_weights and not resume:
            model = model.load(init_weights)
        model.add_callback("on_fit_epoch_end", make_metrics_callback(run.train_metrics_path))

        if resume:
            # Deliberately no other kwargs. With resume=True ultralytics
            # restores every training argument from the checkpoint, and passing
            # them again either conflicts or -- worse -- silently overrides the
            # schedule the first half of the run was trained under, which would
            # make the two halves incomparable within one set of weights.
            model.train(resume=True)
        else:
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

        # Batched. One call per image spent more time on Python and kernel
        # launch overhead than on inference: scoring the 1669-image val split
        # took over ten minutes of rented GPU, on a budget measured in tens of
        # hours. Ultralytics batches a list internally; results come back in
        # input order, which is what lets each one be paired with its own path.
        for start in range(0, len(image_rels), PREDICT_BATCH):
            chunk = image_rels[start : start + PREDICT_BATCH]
            results = model.predict(
                [str(data_root / rel) for rel in chunk],
                conf=PROTOCOL["score_threshold"],
                max_det=int(PROTOCOL["max_det"]),
                verbose=False,
            )
            for image_rel, result in zip(chunk, results, strict=True):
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
