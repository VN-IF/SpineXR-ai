"""Tests for the train/val splitter and the leakage check.

The splitter is a pure function — same (annotations, val_fraction, seed)
must always produce the same split. Patient-level leakage (a study_id
appearing in both train and val) is the single most important property
to lock down for medical-imaging datasets, so we test it directly.
"""

import json

import pandas as pd

from spinexr.data.splitter import split_studies
from spinexr.data.validate import check_no_leakage


def _make_annotations(n_studies: int = 20, images_per_study: int = 2) -> pd.DataFrame:
    """Build a synthetic VinDr-style annotations DataFrame.

    Each study has the same lesion class on every row, cycling through
    a small set of classes so StratifiedShuffleSplit has enough samples
    per stratum to split.
    """
    classes = [
        "Osteophytes",
        "Disc space narrowing",
        "Foraminal stenosis",
        "Vertebral collapse",
    ]
    rows = []
    for s in range(n_studies):
        for i in range(images_per_study):
            rows.append(
                {
                    "image_id": f"img{s:03d}_{i}",
                    "study_id": f"S{s:03d}",
                    "lesion_type": classes[s % len(classes)],
                    "xmin": 100,
                    "ymin": 100,
                    "xmax": 200,
                    "ymax": 200,
                }
            )
    return pd.DataFrame(rows)


class TestSplitStudies:
    def test_no_study_leakage(self):
        split = split_studies(_make_annotations(), val_fraction=0.25, seed=42)
        assert set(split["train_studies"]).isdisjoint(set(split["val_studies"]))

    def test_no_image_leakage(self):
        split = split_studies(_make_annotations(), val_fraction=0.25, seed=42)
        assert set(split["train_images"]).isdisjoint(set(split["val_images"]))

    def test_deterministic_for_same_seed(self):
        anno = _make_annotations()
        a = split_studies(anno, val_fraction=0.25, seed=42)
        b = split_studies(anno, val_fraction=0.25, seed=42)
        assert a == b

    def test_different_seeds_give_different_splits(self):
        anno = _make_annotations()
        a = split_studies(anno, val_fraction=0.25, seed=42)
        b = split_studies(anno, val_fraction=0.25, seed=7)
        assert a["val_studies"] != b["val_studies"]

    def test_val_fraction_approximately_respected(self):
        split = split_studies(_make_annotations(n_studies=40), val_fraction=0.25, seed=42)
        n_total = len(split["train_studies"]) + len(split["val_studies"])
        ratio = len(split["val_studies"]) / n_total
        assert 0.20 <= ratio <= 0.30  # tolerate stratifier rounding

    def test_all_studies_assigned(self):
        anno = _make_annotations()
        split = split_studies(anno, val_fraction=0.25, seed=42)
        assigned = set(split["train_studies"]) | set(split["val_studies"])
        assert assigned == set(anno["study_id"].unique())

    def test_images_grouped_by_study(self):
        # Every image of a given study must end up in the same split — no
        # patient ever appears on both sides.
        anno = _make_annotations(n_studies=20, images_per_study=3)
        split = split_studies(anno, val_fraction=0.25, seed=42)
        image_to_study = dict(zip(anno["image_id"], anno["study_id"], strict=False))
        train_studies_via_images = {image_to_study[i] for i in split["train_images"]}
        val_studies_via_images = {image_to_study[i] for i in split["val_images"]}
        assert train_studies_via_images.isdisjoint(val_studies_via_images)


class TestNoLeakage:
    """Validate that `check_no_leakage` catches both image and study overlap."""

    def _write_splits(
        self,
        splits_dir,
        train_paths: list[str],
        val_paths: list[str],
        test_paths: list[str],
        studies: dict[str, list[str]],
    ):
        splits_dir.mkdir(parents=True, exist_ok=True)
        (splits_dir / "train.txt").write_text("\n".join(train_paths) + "\n" if train_paths else "")
        (splits_dir / "val.txt").write_text("\n".join(val_paths) + "\n" if val_paths else "")
        (splits_dir / "test.txt").write_text("\n".join(test_paths) + "\n" if test_paths else "")
        (splits_dir / "split_info.json").write_text(json.dumps({"studies": studies}))

    def test_disjoint_splits_pass(self, tmp_dir):
        splits_dir = tmp_dir / "splits"
        self._write_splits(
            splits_dir,
            train_paths=["interim/images/train/a.jpg", "interim/images/train/b.jpg"],
            val_paths=["interim/images/train/c.jpg"],
            test_paths=["interim/images/test/d.jpg"],
            studies={"train": ["S1"], "val": ["S2"], "test": ["S3"]},
        )
        assert check_no_leakage(splits_dir) is True

    def test_image_overlap_between_train_and_val_fails(self, tmp_dir):
        splits_dir = tmp_dir / "splits"
        self._write_splits(
            splits_dir,
            train_paths=["interim/images/train/a.jpg", "interim/images/train/b.jpg"],
            val_paths=["interim/images/train/b.jpg"],  # b also in train
            test_paths=[],
            studies={"train": ["S1"], "val": ["S2"], "test": []},
        )
        assert check_no_leakage(splits_dir) is False

    def test_study_overlap_fails_even_when_images_are_disjoint(self, tmp_dir):
        # Different image_ids but the same study_id reused across train and val.
        # This is the patient-level leakage that motivates the whole splitter.
        splits_dir = tmp_dir / "splits"
        self._write_splits(
            splits_dir,
            train_paths=["interim/images/train/a.jpg"],
            val_paths=["interim/images/train/b.jpg"],
            test_paths=[],
            studies={"train": ["S1"], "val": ["S1", "S2"], "test": []},
        )
        assert check_no_leakage(splits_dir) is False
