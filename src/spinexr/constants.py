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
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
CONFIGS_DIR = PROJECT_ROOT / "configs"


# ---------------------------------------------------------------------------
# VinDr-SpineXR class mapping — loaded from configs/classes.yaml so the
# YAML file stays the single source of truth. "No finding" is not a class
# (no bbox); images with no findings are kept as empty label files.
# ---------------------------------------------------------------------------
def _load_classes() -> tuple[dict[str, int], list[str], list[str], list[str]]:
    """Load the (id, en, vn, fr) class mapping from configs/classes.yaml.

    Returns:
        (LESION_CLASSES dict[en -> id], CLASS_NAMES list[en],
         CLASS_NAMES_VN list[vn], CLASS_NAMES_FR list[fr]).
    """
    classes_path = CONFIGS_DIR / "classes.yaml"
    with open(classes_path) as f:
        config = yaml.safe_load(f) or {}
    entries = sorted(config.get("classes", []), key=lambda c: c["id"])
    if [c["id"] for c in entries] != list(range(len(entries))):
        raise ValueError(
            f"{classes_path}: class ids must be a contiguous 0..N-1 sequence, "
            f"got {[c['id'] for c in entries]}"
        )
    lesion_classes = {c["en"]: c["id"] for c in entries}
    names_en = [c["en"] for c in entries]
    names_vn = [c["vn"] for c in entries]
    names_fr = [c["fr"] for c in entries]
    return lesion_classes, names_en, names_vn, names_fr


LESION_CLASSES, CLASS_NAMES, CLASS_NAMES_VN, CLASS_NAMES_FR = _load_classes()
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

# Project-invariant data-split seed. Hardcoded (not read from any experiment
# config) so that every model — across every framework — is trained and scored
# on the IDENTICAL partition. Changing this number reshuffles the split and
# invalidates every cross-model comparison already recorded; do not vary it.
#
# Each run records the sha256 of its split files in its manifest, so a change
# here is detectable after the fact rather than merely forbidden.
#
# Training-time RNG (model init, augmentation, dataloader shuffle) is separate:
# it comes from `train.seed` in the experiment config chain, and varying THAT
# is how you produce a second seed for a variance estimate.
RANDOM_SEED: int = 42
