"""Training entry point for the SpineXR detection pipelines.

Supports two Ultralytics-compatible families dispatched by model name:
    - YOLO  (yolo11s.pt, yolo11s-p2.yaml, ...)   → ultralytics.YOLO
    - RTDETR (rtdetr-l.pt, rtdetr-x.pt, ...)     → ultralytics.RTDETR
Sparse R-CNN (configs/train_sparse_rcnn.yaml) is NOT handled here — it
requires MMDetection and a separate runner; see the config file for setup.
"""

import json
import logging
from pathlib import Path

import yaml
from ultralytics import RTDETR, YOLO

from spinexr.constants import RANDOM_SEED
from spinexr.utils import set_seed

try:
    import wandb

    _WANDB = True
except ImportError:
    _WANDB = False


def _init_wandb(config: dict, resume: bool = False, run_dir: Path | None = None) -> None:
    """Initialize W&B run with full hyperparameter config.

    Pops wandb_project and wandb_entity from config in-place so they are not
    forwarded to ultralytics model.train().  When wandb is not installed the
    keys are still popped (so ultralytics never sees them) and the function
    returns silently.

    Persists the W&B run id under the same directory ultralytics uses for
    its checkpoints. With `resume=True` we feed the recorded id back to
    wandb so the training continues in the SAME UI run rather than being
    split into a new one (`resume="allow"` without an id silently creates
    a new run, breaking loss-curve and mAP continuity).
    """
    wb_project = config.pop("wandb_project", "spinexr")
    wb_entity = config.pop("wandb_entity", None) or None  # "" -> None

    if not _WANDB:
        return

    if run_dir is not None:
        config["project"] = str(run_dir.parent)
        config["name"] = run_dir.name

    project_dir = Path(config.get("project", "runs"))
    name = config.get("name", "spinexr")
    run_dir = run_dir or (project_dir / name)
    id_file = run_dir / "wandb_id.txt"
    run_id = (id_file.read_text().strip() or None) if (resume and id_file.exists()) else None

    run = wandb.init(
        project=wb_project,
        entity=wb_entity,
        name=name,
        config=dict(config),
        id=run_id,
        resume="allow",
    )

    if run is not None and run_id is None:
        # First-time init — record the run id for any future resume.
        id_file.parent.mkdir(parents=True, exist_ok=True)
        id_file.write_text(run.id)


def _make_last_pt_callback():
    """Return an on_fit_epoch_end callback that uploads last.pt to W&B artifacts.

    Runs inside on_fit_epoch_end (before ultralytics' on_train_end which calls
    wandb.finish()), so wandb.run is still active when we log the artifact.
    We detect the final epoch by schedule OR early-stopping flag.
    """

    def _on_fit_epoch_end(trainer) -> None:
        if not _WANDB or wandb.run is None:
            return
        is_final = trainer.epoch >= trainer.epochs - 1 or getattr(trainer, "stop", False)
        if not is_final:
            return
        last_pt = Path(trainer.save_dir) / "weights" / "last.pt"
        if not last_pt.exists():
            return
        artifact = wandb.Artifact(
            name=f"checkpoint-{wandb.run.name}",
            type="model",
            metadata={"checkpoint": "last", "epoch": trainer.epoch},
        )
        artifact.add_file(str(last_pt), name="last.pt")
        wandb.log_artifact(artifact)

    return _on_fit_epoch_end


def _per_class_metrics(trainer) -> dict[str, float]:
    """Best-effort extraction of per-class AP50 / AP50-95 from validator.

    Per-class metrics are CRITICAL on a 46×-imbalanced dataset: global mAP
    is dominated by the head class (Osteophytes) and can hide rare-class
    collapse — the exact failure mode of the prior YOLO11x run, where global
    mAP looked OK while 71-93% of rare lesions were classified as background.

    Falls back to {} silently if ultralytics changes its validator schema.
    """
    out: dict[str, float] = {}
    try:
        v = getattr(trainer, "validator", None)
        box = getattr(getattr(v, "metrics", None), "box", None)
        if box is None:
            return out
        ap50_arr = getattr(box, "ap50", None)
        ap_arr = getattr(box, "ap", None)
        ap_class_index = getattr(box, "ap_class_index", None)
        if ap50_arr is None or ap_arr is None or ap_class_index is None:
            return out

        names = trainer.data.get("names", {}) if hasattr(trainer, "data") else {}
        for arr_idx, cls_idx in enumerate(ap_class_index):
            cls_idx = int(cls_idx)
            cls_name = (
                names[cls_idx]
                if isinstance(names, dict) and cls_idx in names
                else (
                    names[cls_idx]
                    if isinstance(names, list) and cls_idx < len(names)
                    else f"cls{cls_idx}"
                )
            )
            # ap_arr is per-class mean over IoU thresholds (mAP50-95).
            ap50 = float(ap50_arr[arr_idx])
            ap5095 = (
                float(ap_arr[arr_idx].mean())
                if hasattr(ap_arr[arr_idx], "mean")
                else float(ap_arr[arr_idx])
            )
            safe = str(cls_name).replace(" ", "_")
            out[f"AP50_{safe}"] = round(ap50, 6)
            out[f"AP5095_{safe}"] = round(ap5095, 6)
    except Exception:
        logging.warning("Per-class metric extraction failed", exc_info=True)
    return out


def _make_metrics_log_callback(log_path: Path):
    """Return an on_fit_epoch_end callback that appends one JSON line per epoch.

    Schema per line:
        {"epoch": N,
         "box_loss": X, "cls_loss": X, "dfl_loss": X,
         "mAP50": X, "mAP50_95": X,
         "AP50_Osteophytes": X, "AP5095_Osteophytes": X, ...   (per class)
        }

    Written to log_path (JSONL) so downstream tools can parse without CSV.
    Never raises — training must never die because of a log write.
    """

    def _on_fit_epoch_end(trainer) -> None:
        try:
            names = list(getattr(trainer, "loss_names", ["box_loss", "cls_loss", "dfl_loss"]))
            tloss = getattr(trainer, "tloss", None)

            losses: dict = {}
            if tloss is not None:
                vals = tloss.tolist() if hasattr(tloss, "tolist") else [float(tloss)]
                for i, name in enumerate(names):
                    if i < len(vals):
                        losses[name] = round(vals[i], 6)

            m = getattr(trainer, "metrics", {})
            entry = {
                "epoch": int(trainer.epoch),
                **losses,
                "mAP50": round(float(m.get("metrics/mAP50(B)", 0.0)), 6),
                "mAP50_95": round(float(m.get("metrics/mAP50-95(B)", 0.0)), 6),
                **_per_class_metrics(trainer),
            }

            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception:
            logging.warning("Metrics log failed", exc_info=True)

    return _on_fit_epoch_end


def _resolve_data_path(data_path: str | Path, config_path: Path | None = None) -> str:
    path = Path(data_path)
    if not path.is_absolute():
        base_dir = config_path.parent if config_path is not None else Path.cwd()
        path = (base_dir / path).resolve()
    return str(path)


def _select_model_class(model_name: str):
    """Return ultralytics.RTDETR for rtdetr-* model names, else ultralytics.YOLO.

    Both classes expose the same .train() / .add_callback() API so the rest
    of train_model() is framework-agnostic. The metrics callback reads
    trainer.loss_names which RT-DETR populates as ('giou_loss', 'cls_loss',
    'l1_loss') — handled generically by _make_metrics_log_callback.
    """
    return RTDETR if model_name.lower().startswith("rtdetr") else YOLO


def train_model(
    config_path: Path,
    resume: bool = False,
    weights: Path | None = None,
) -> None:
    """Train a SpineXR detection pipeline from a YAML config.

    Args:
        config_path: Path to a pipeline config YAML (configs/train_*.yaml).
        resume: If True, resume from last checkpoint.
        weights: Explicit checkpoint path for resume (overrides auto-detect).
            Ignored when resume is False.
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)

    seed = int(config.get("seed", RANDOM_SEED))
    deterministic = bool(config.get("deterministic", False))
    set_seed(seed, deterministic=deterministic)

    checkpoint: Path | None = None
    run_dir: Path | None = None
    if resume:
        # ultralytics requires the checkpoint file to be passed as the model,
        # not the base weights — YOLO("yolov8m.pt") + resume=True is a no-op.
        checkpoint = Path(
            weights
            or Path(config.get("project", "runs"))
            / config.get("name", "spinexr")
            / "weights"
            / "last.pt"
        )
        if not checkpoint.exists():
            raise FileNotFoundError(
                f"Cannot resume: checkpoint not found at {checkpoint}.\n"
                "Run training first, or pass --weights with an explicit path."
            )
        run_dir = checkpoint.parent.parent
        expected_run_dir = Path(config.get("project", "runs")) / config.get("name", "spinexr")
        if expected_run_dir.resolve() != run_dir.resolve():
            config["project"] = str(run_dir.parent)
            config["name"] = run_dir.name
        config["resume"] = True

    _init_wandb(
        config,
        resume=resume,
        run_dir=run_dir,
    )  # pops wandb_project / wandb_entity; inits run

    model_name = config.pop("model", "yolov8m.pt")
    data_path = _resolve_data_path(
        config.pop("data", "configs/data.yaml"),
        config_path,
    )
    config.pop("deterministic", None)

    if resume and checkpoint is not None:
        model_name = str(checkpoint)

    project_dir = Path(config.get("project", "runs"))
    name = config.get("name", "spinexr")
    log_path = project_dir / name / "train_metrics.jsonl"

    model_cls = _select_model_class(model_name)
    model = model_cls(model_name)
    model.add_callback("on_fit_epoch_end", _make_metrics_log_callback(log_path))
    if _WANDB:
        model.add_callback("on_fit_epoch_end", _make_last_pt_callback())
    results = model.train(data=data_path, **config)
    return results


def train_prototype(
    data_yaml: str = "configs/data.yaml",
    epochs: int = 50,
    imgsz: int = 1024,
    seed: int = RANDOM_SEED,
    config_path: Path | None = None,
) -> None:
    """Toolchain smoke test — quick YOLO11s run on a 500-image subset.

    Not representative of any of the three benchmarked pipelines (Sparse
    R-CNN baseline, YOLO11s+P2, RT-DETR-l) — its purpose is to verify the
    Ultralytics + dataset + W&B + callback wiring works end-to-end on a
    short schedule. For correctness signal use `make sanity` (overfit-1-batch);
    for representative results use the pipeline-specific make targets.
    """
    deterministic = False
    if config_path is not None:
        with open(config_path) as f:
            config = yaml.safe_load(f) or {}
        data_yaml = config.get("data", data_yaml)
        seed = int(config.get("seed", seed))
        deterministic = bool(config.get("deterministic", False))

    set_seed(seed, deterministic=deterministic)

    data_yaml = _resolve_data_path(data_yaml, config_path)

    _init_wandb({"name": "spinexr_prototype", "wandb_project": "spinexr", "wandb_entity": ""})

    model = YOLO("yolo11s.pt")
    model.add_callback(
        "on_fit_epoch_end",
        _make_metrics_log_callback(Path("runs") / "spinexr_prototype" / "train_metrics.jsonl"),
    )
    if _WANDB:
        model.add_callback("on_fit_epoch_end", _make_last_pt_callback())
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=8,
        patience=15,
        seed=seed,
        project="runs",
        name="spinexr_prototype",
        exist_ok=True,
        amp=True,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.15,
        degrees=5.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
    )
    return results
