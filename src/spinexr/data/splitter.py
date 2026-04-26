"""Stratified train/val split by study_id to prevent data leakage.

One study can have multiple images (AP + lateral views of the same patient).
Splitting at the image level would leak patient data between train and val.
We split at the study level and stratify by the most severe lesion type.
"""

import json
import shutil
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from tqdm import tqdm

from spinexr.constants import RANDOM_SEED, VAL_FRACTION
from spinexr.utils import set_seed

# Severity ranking (higher = more severe, used for stratification)
SEVERITY_RANK = {
    "No finding": 0,
    "Osteophytes": 1,
    "Disc space narrowing": 2,
    "Foraminal stenosis": 3,
    "Other lesions": 4,
    "Spondylolysthesis": 5,
    "Surgical implant": 6,
    "Vertebral collapse": 7,
}


def get_study_primary_label(annotations: pd.DataFrame) -> pd.DataFrame:
    """Assign each study its most severe lesion type (for stratification)."""
    annotations = annotations.copy()
    annotations["severity"] = annotations["lesion_type"].map(SEVERITY_RANK).fillna(0)

    study_labels = annotations.groupby("study_id")["severity"].max().reset_index()
    # Map back to label name
    rank_to_label = {v: k for k, v in SEVERITY_RANK.items()}
    study_labels["primary_label"] = study_labels["severity"].map(rank_to_label)

    return study_labels[["study_id", "primary_label"]]


def split_train_val(
    annotations: pd.DataFrame,
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path,
    val_fraction: float = VAL_FRACTION,
    seed: int = RANDOM_SEED,
) -> dict:
    """Split dataset into train/val by study_id with stratification.

    Args:
        annotations: Normalized annotations DataFrame.
        images_dir: Directory containing converted JPG images.
        labels_dir: Directory containing YOLO .txt labels.
        output_dir: Root output directory (data/processed/).
        val_fraction: Fraction for validation set.
        seed: Random seed for reproducibility.

    Returns:
        Split statistics dict.
    """
    set_seed(seed)

    # Get study-level labels for stratification
    study_labels = get_study_primary_label(annotations)

    # Map image_id -> study_id
    image_to_study = (
        annotations[["image_id", "study_id"]]
        .drop_duplicates()
        .set_index("image_id")["study_id"]
        .to_dict()
    )

    # Stratified split at study level
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    studies = study_labels["study_id"].values
    labels = study_labels["primary_label"].values

    train_idx, val_idx = next(splitter.split(studies, labels))
    train_studies = set(studies[train_idx])
    val_studies = set(studies[val_idx])

    # Map studies to image lists
    train_images = [img for img, study in image_to_study.items() if study in train_studies]
    val_images = [img for img, study in image_to_study.items() if study in val_studies]

    # Copy/link files to processed directory
    stats = {
        "train_images": 0,
        "val_images": 0,
        "train_studies": len(train_studies),
        "val_studies": len(val_studies),
    }

    for split_name, image_list in [("train", train_images), ("val", val_images)]:
        img_out = output_dir / "images" / split_name
        lbl_out = output_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for image_id in tqdm(image_list, desc=f"Copying {split_name}", unit="file"):
            # Copy image
            src_img = images_dir / f"{image_id}.jpg"
            dst_img = img_out / f"{image_id}.jpg"
            if src_img.exists() and not dst_img.exists():
                shutil.copy2(str(src_img), str(dst_img))

            # Copy label
            src_lbl = labels_dir / f"{image_id}.txt"
            dst_lbl = lbl_out / f"{image_id}.txt"
            if src_lbl.exists() and not dst_lbl.exists():
                shutil.copy2(str(src_lbl), str(dst_lbl))

            stats[f"{split_name}_images"] += 1

    # Save split mapping
    split_info = {
        "seed": seed,
        "val_fraction": val_fraction,
        "train_studies": sorted(train_studies),
        "val_studies": sorted(val_studies),
        "train_images": sorted(train_images),
        "val_images": sorted(val_images),
    }
    splits_path = output_dir / "splits.json"
    splits_path.write_text(json.dumps(split_info, indent=2))

    print("✓ Split complete:")
    print(f"  Train: {stats['train_images']} images ({stats['train_studies']} studies)")
    print(f"  Val:   {stats['val_images']} images ({stats['val_studies']} studies)")
    print(f"  Saved mapping to {splits_path}")

    return stats
