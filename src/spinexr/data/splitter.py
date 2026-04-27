"""Stratified train/val split by study_id to prevent data leakage.

One study_id corresponds to one patient session — splitting at the image
level would leak patient anatomy across train/val. We split at study
level (closest proxy to "patient" available in the public CSVs) and
stratify by the most severe lesion type per study.

This module produces image-id lists. Materialising them as
`data/splits/{train,val}.txt` is the script's job (`scripts/split_dataset.py`).
"""

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from spinexr.constants import RANDOM_SEED, VAL_FRACTION
from spinexr.utils import set_seed

# Higher rank = more severe finding. Used to give each study a single
# primary label that StratifiedShuffleSplit can balance on.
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
    rank_to_label = {v: k for k, v in SEVERITY_RANK.items()}
    study_labels["primary_label"] = study_labels["severity"].map(rank_to_label)
    return study_labels[["study_id", "primary_label"]]


def split_studies(
    annotations: pd.DataFrame,
    val_fraction: float = VAL_FRACTION,
    seed: int = RANDOM_SEED,
) -> dict[str, list[str]]:
    """Split annotated studies into train/val groups by study_id.

    Pure function — no I/O. The same `(annotations, val_fraction, seed)`
    triple always returns the same lists.

    Args:
        annotations: Normalized annotations DataFrame with `image_id`,
            `study_id`, `lesion_type` columns. Train split only.
        val_fraction: Fraction of studies to put in val.
        seed: Random seed (passed to set_seed and to StratifiedShuffleSplit).

    Returns:
        {
            "train_studies": sorted[str], "val_studies": sorted[str],
            "train_images": sorted[str], "val_images": sorted[str],
        }
        train_studies and val_studies are disjoint by construction
        (StratifiedShuffleSplit splits the study list, so no study_id
        can appear in both groups).
    """
    set_seed(seed)
    study_labels = get_study_primary_label(annotations)
    image_to_study = (
        annotations[["image_id", "study_id"]]
        .drop_duplicates()
        .set_index("image_id")["study_id"]
        .to_dict()
    )
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    studies = study_labels["study_id"].values
    labels = study_labels["primary_label"].values
    train_idx, val_idx = next(splitter.split(studies, labels))
    train_studies = set(studies[train_idx])
    val_studies = set(studies[val_idx])

    train_images = sorted(img for img, study in image_to_study.items() if study in train_studies)
    val_images = sorted(img for img, study in image_to_study.items() if study in val_studies)

    return {
        "train_studies": sorted(train_studies),
        "val_studies": sorted(val_studies),
        "train_images": train_images,
        "val_images": val_images,
    }
