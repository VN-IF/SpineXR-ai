"""YOLOv8 training for SpineXR abnormality detection."""

from pathlib import Path

import yaml
from ultralytics import YOLO

from spinexr.constants import RANDOM_SEED
from spinexr.utils import set_seed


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

    model_name = config.pop("model", "yolov8m.pt")
    data_path = config.pop("data", "configs/data.yaml")

    model = YOLO(model_name)

    if resume:
        config["resume"] = True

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
        # Conservative augmentation for medical images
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
