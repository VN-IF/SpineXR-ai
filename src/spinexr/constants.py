"""Project-wide constants for SpineXR."""

from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Paths (relative to project root)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
RUNS_DIR = PROJECT_ROOT / "runs"
CONFIGS_DIR = PROJECT_ROOT / "configs"

# ---------------------------------------------------------------------------
# VinDr-SpineXR class mapping
# "No finding" is excluded: it has no bounding boxes.
# Images with "No finding" are kept as negative samples (empty label files).
# ---------------------------------------------------------------------------
LESION_CLASSES: dict[str, int] = {
    "Osteophytes": 0,
    "Disc space narrowing": 1,
    "Foraminal stenosis": 2,
    "Other lesions": 3,
    "Spondylolysthesis": 4,
    "Surgical implant": 5,
    "Vertebral collapse": 6,
}

CLASS_NAMES: list[str] = list(LESION_CLASSES.keys())
NUM_CLASSES: int = len(LESION_CLASSES)

# ---------------------------------------------------------------------------
# DICOM conversion parameters
# ---------------------------------------------------------------------------
DEFAULT_IMAGE_SIZE: int = 1024  # Longest side in pixels
CLAHE_CLIP_LIMIT: float = 2.0
CLAHE_TILE_GRID: tuple[int, int] = (8, 8)
JPEG_QUALITY: int = 95

# ---------------------------------------------------------------------------
# Dataset split
# ---------------------------------------------------------------------------
VAL_FRACTION: float = 0.2


def _load_seed_from_train_config() -> int:
    """Read seed from configs/train.yaml so RANDOM_SEED stays in sync with training."""
    train_config = CONFIGS_DIR / "train.yaml"
    if train_config.exists():
        with open(train_config) as f:
            config = yaml.safe_load(f) or {}
        if "seed" in config:
            return int(config["seed"])
    return 42  # fallback when config is missing or has no seed key


RANDOM_SEED: int = _load_seed_from_train_config()

# ---------------------------------------------------------------------------
# Week 1 prototyping
# ---------------------------------------------------------------------------
PROTOTYPE_N_IMAGES: int = 500
