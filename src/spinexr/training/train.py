"""YOLOv8 training for SpineXR abnormality detection."""

from pathlib import Path

import yaml
from ultralytics import YOLO

from spinexr.constants import RANDOM_SEED
from spinexr.utils import set_seed

try:
    import wandb

    _WANDB = True
except ImportError:
    _WANDB = False


def _init_wandb(config: dict) -> None:
    """Initialize W&B run with full hyperparameter config.

    Pops wandb_project and wandb_entity from config in-place so they are not
    forwarded to ultralytics model.train().  When wandb is not installed the
    keys are still popped (so ultralytics never sees them) and the function
    returns silently.
    """
    wb_project = config.pop("wandb_project", "spinexr")
    wb_entity = config.pop("wandb_entity", None) or None  # "" -> None

    if not _WANDB:
        return

    wandb.init(
        project=wb_project,
        entity=wb_entity,
        name=config.get("name", "spinexr"),
        config=dict(config),
        resume="allow",
    )


def train_model(
    config_path: Path,
    resume: bool = False,
) -> None:
    """Train YOLOv8 model using configuration from YAML file.

    Args:
        config_path: Path to train.yaml configuration file.
        resume: If True, resume from last checkpoint.
    """
    with open(config_path) as f:
        config = yaml.safe_load(f)

    seed = int(config.get("seed", RANDOM_SEED))
    set_seed(seed)

    _init_wandb(config)  # pops wandb_project / wandb_entity; inits run

    model_name = config.pop("model", "yolov8m.pt")
    data_path = config.pop("data", "configs/data.yaml")

    if resume:
        config["resume"] = True

    model = YOLO(model_name)
    results = model.train(data=data_path, **config)
    return results


def train_prototype(
    data_yaml: str = "configs/data.yaml",
    epochs: int = 50,
    imgsz: int = 1024,
    seed: int = RANDOM_SEED,
) -> None:
    """Quick training run on prototype subset (Week 1).

    Uses YOLOv8n (nano) for fast iteration.
    """
    set_seed(seed)

    _init_wandb({"name": "spinexr_prototype", "wandb_project": "spinexr", "wandb_entity": ""})

    model = YOLO("yolov8n.pt")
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
