"""Stratified train/val split by study_id to prevent data leakage.

One study_id corresponds to one patient session — splitting at the image
level would leak patient anatomy across train/val. We split at study
level (closest proxy to "patient" available in the public CSVs) and
stratify on the multi-hot vector of lesion classes the study contains
(MultilabelStratifiedShuffleSplit). 25.6% of lesion images carry more
than one class (per EDA §2), so picking a single "primary" label drops
real co-occurrence information from the stratifier and leaves middle
classes (Foraminal stenosis, Other lesions) at the mercy of seed luck.
A single-label fallback is kept for environments where iterstrat is
unavailable so `make split` still runs.

This module produces image-id lists. Materialising them as
`data/splits/{train,val}.txt` is the script's job (`scripts/split_dataset.py`),
which also applies the per-image oversampling factors from
`compute_image_oversample_factors()` to the train list.
"""

import math

import numpy as np
import pandas as pd

from spinexr.constants import LESION_CLASSES, RANDOM_SEED, VAL_FRACTION
from spinexr.utils import set_seed

# Higher rank = more severe finding. Kept for `get_study_primary_label`,
# which is consumed by EDA cell 17 and by the single-label fallback below.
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
    """Assign each study its most severe lesion type (single-label fallback)."""
    annotations = annotations.copy()
    annotations["severity"] = annotations["lesion_type"].map(SEVERITY_RANK).fillna(0)
    study_labels = annotations.groupby("study_id")["severity"].max().reset_index()
    rank_to_label = {v: k for k, v in SEVERITY_RANK.items()}
    study_labels["primary_label"] = study_labels["severity"].map(rank_to_label)
    return study_labels[["study_id", "primary_label"]]


def _study_multihot_matrix(annotations: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """Return `(sorted study_ids, [n_studies, n_classes] multi-hot matrix)`.

    Each study gets a 7-bit vector marking which lesion types appear in
    any of its images. "No finding" rows do not contribute to any class,
    so a normal study yields an all-zero row — the multilabel stratifier
    treats that as its own balancing bucket.
    """
    classes = sorted(LESION_CLASSES, key=LESION_CLASSES.get)
    cls_to_col = {c: i for i, c in enumerate(classes)}
    studies = sorted(annotations["study_id"].unique())
    study_idx = {s: i for i, s in enumerate(studies)}

    matrix = np.zeros((len(studies), len(classes)), dtype=np.uint8)
    lesions = annotations[annotations["lesion_type"].isin(cls_to_col)]
    for s, c in zip(lesions["study_id"], lesions["lesion_type"], strict=False):
        matrix[study_idx[s], cls_to_col[c]] = 1
    return studies, matrix


def split_studies(
    annotations: pd.DataFrame,
    val_fraction: float = VAL_FRACTION,
    seed: int = RANDOM_SEED,
) -> dict[str, list[str]]:
    """Split annotated studies into train/val groups by study_id.

    Pure function — no I/O. The same `(annotations, val_fraction, seed)`
    triple always returns the same lists.

    Stratification is on the per-study multi-hot lesion vector
    (`MultilabelStratifiedShuffleSplit`) so that classes which co-occur
    with more frequent ones (e.g. Foraminal stenosis often shows up
    alongside Osteophytes) keep their representation in val. Falls back
    to single-label max-severity stratification if `iterstrat` is not
    installed — same behaviour as before, just more sensitive to seed.

    Returns:
        {
            "train_studies": sorted[str], "val_studies": sorted[str],
            "train_images": sorted[str], "val_images": sorted[str],
        }
        train_studies and val_studies are disjoint by construction.
    """
    set_seed(seed)
    studies, matrix = _study_multihot_matrix(annotations)
    studies_arr = np.array(studies)

    try:
        from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

        splitter = MultilabelStratifiedShuffleSplit(
            n_splits=1, test_size=val_fraction, random_state=seed
        )
        train_idx, val_idx = next(splitter.split(np.arange(len(studies)), matrix))
    except ImportError:
        from sklearn.model_selection import StratifiedShuffleSplit

        study_labels = (
            get_study_primary_label(annotations)
            .set_index("study_id")
            .loc[studies, "primary_label"]
            .values
        )
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
        train_idx, val_idx = next(splitter.split(np.arange(len(studies)), study_labels))

    train_studies = set(studies_arr[train_idx])
    val_studies = set(studies_arr[val_idx])

    image_to_study = (
        annotations[["image_id", "study_id"]]
        .drop_duplicates()
        .set_index("image_id")["study_id"]
        .to_dict()
    )

    train_images = sorted(img for img, study in image_to_study.items() if study in train_studies)
    val_images = sorted(img for img, study in image_to_study.items() if study in val_studies)

    return {
        "train_studies": sorted(train_studies),
        "val_studies": sorted(val_studies),
        "train_images": train_images,
        "val_images": val_images,
    }


def compute_image_oversample_factors(
    annotations: pd.DataFrame,
    train_image_ids: list[str],
    max_dup: int = 8,
) -> dict[str, int]:
    """Per-image duplication factor for offline class-balanced oversampling.

    For each lesion class, weight = `round(sqrt(max_count / class_count))`
    capped at `max_dup`. Each image's factor is the max weight over the
    classes its bboxes carry. No-finding images get 1 (no oversampling).

    Returns dict[image_id -> int] in `[1, max_dup]`. Used by
    `scripts/split_dataset.py` to materialise an expanded `train.txt` —
    i.e. each image path appears `factor` times. Affects ONLY train.

    Why offline (path-list duplication) instead of a runtime sampler:
    Ultralytics `YOLODataset` does not expose a hook for
    `WeightedRandomSampler` without subclassing internals; a duplicated
    path list achieves the same epoch-level effect with zero LoC of
    model code, at the cost of a slightly larger train.txt.

    The square-root schedule (rather than linear) keeps the head class
    from being trivialised: with counts (Osteophytes 7,144) vs
    (Vertebral collapse 152), linear would dup the rare class ~47x and
    the head still sees the same epoch count, dwarfing val updates and
    inflating epoch wall-clock. sqrt → ~7x dup, balanced enough to
    surface rare-class loss without exploding the schedule.

    Pass `max_dup=1` to disable oversampling entirely.
    """
    if max_dup <= 1:
        return {img: 1 for img in train_image_ids}

    train_set = set(train_image_ids)
    lesions = annotations[
        annotations["lesion_type"].isin(LESION_CLASSES) & annotations["image_id"].isin(train_set)
    ]
    class_counts = lesions["lesion_type"].value_counts()
    if class_counts.empty:
        return {img: 1 for img in train_image_ids}

    max_cnt = int(class_counts.max())
    cls_weight = {
        c: max(1, min(max_dup, int(round(math.sqrt(max_cnt / int(cnt))))))
        for c, cnt in class_counts.items()
    }

    image_weight: dict[str, int] = {}
    for img_id, group in lesions.groupby("image_id"):
        image_weight[img_id] = max(cls_weight.get(c, 1) for c in group["lesion_type"])

    return {img: image_weight.get(img, 1) for img in train_image_ids}


def assert_val_coverage(
    annotations: pd.DataFrame,
    val_image_ids: list[str],
    min_per_class: int = 30,
) -> dict[str, int]:
    """Raise if any lesion class has fewer than `min_per_class` bbox in val.

    Per-class AP on a tiny support is not statistically meaningful, so a
    rare-class drop in val turns the per-epoch "watch list" metric into
    noise. Vertebral collapse (the floor) has ~268 train bboxes; with
    20% val that should leave ~50-60 — comfortably above 30. If a seed
    drops below the threshold, fail at split time rather than misread
    training curves later.

    Returns the per-class val bbox count dict.
    """
    val_set = set(val_image_ids)
    val_bboxes = annotations[
        annotations["lesion_type"].isin(LESION_CLASSES) & annotations["image_id"].isin(val_set)
    ]
    raw_counts = val_bboxes["lesion_type"].value_counts().to_dict()
    counts = {c: int(raw_counts.get(c, 0)) for c in LESION_CLASSES}
    short = {c: n for c, n in counts.items() if n < min_per_class}
    if short:
        details = ", ".join(f"{c}={n}" for c, n in sorted(short.items()))
        raise ValueError(
            f"Val coverage too low (min_per_class={min_per_class}): {details}. "
            "Try a different --seed, raise --val-fraction, or lower "
            "--min-val-instances explicitly if you accept the risk."
        )
    return counts
