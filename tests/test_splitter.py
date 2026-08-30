"""Tests for the train/val splitter and the leakage check.

The splitter is a pure function — same (annotations, val_fraction, seed)
must always produce the same split. Patient-level leakage (a study_id
appearing in both train and val) is the single most important property
to lock down for medical-imaging datasets, so we test it directly.
"""

import json

import pandas as pd
import pytest

from spinexr.data.splitter import (
    assert_val_coverage,
    compute_image_oversample_factors,
    split_studies,
)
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


def _imbalanced_annotations() -> pd.DataFrame:
    """Build an annotation set with deliberate 8x class-count imbalance.

    Class A: 8 studies x 1 bbox = 8 bboxes.
    Class B: 1 study  x 1 bbox = 1 bbox.
    The oversample helper should boost the rare-class image's factor
    above the head class.
    """
    rows: list[dict] = []
    for s in range(8):
        rows.append(
            {
                "image_id": f"img_a_{s}",
                "study_id": f"SA{s}",
                "lesion_type": "Osteophytes",
                "xmin": 0,
                "ymin": 0,
                "xmax": 10,
                "ymax": 10,
            }
        )
    rows.append(
        {
            "image_id": "img_b_0",
            "study_id": "SB0",
            "lesion_type": "Vertebral collapse",
            "xmin": 0,
            "ymin": 0,
            "xmax": 10,
            "ymax": 10,
        }
    )
    return pd.DataFrame(rows)


class TestComputeImageOversampleFactors:
    def test_rare_class_image_dup_higher_than_head_class(self):
        anno = _imbalanced_annotations()
        train_ids = anno["image_id"].tolist()

        factors = compute_image_oversample_factors(anno, train_ids, max_dup=8)

        head_dup = factors["img_a_0"]
        rare_dup = factors["img_b_0"]
        assert rare_dup > head_dup, (
            f"Rare-class image should be duplicated more than head-class image: "
            f"rare={rare_dup}, head={head_dup}"
        )
        assert head_dup == 1, "Head class image should not be duplicated"

    def test_max_dup_caps_factor(self):
        anno = _imbalanced_annotations()
        train_ids = anno["image_id"].tolist()

        factors = compute_image_oversample_factors(anno, train_ids, max_dup=2)
        assert max(factors.values()) <= 2

    def test_max_dup_one_disables_oversampling(self):
        anno = _imbalanced_annotations()
        train_ids = anno["image_id"].tolist()

        factors = compute_image_oversample_factors(anno, train_ids, max_dup=1)
        assert all(f == 1 for f in factors.values())

    def test_no_finding_image_gets_factor_one(self):
        anno = pd.concat(
            [
                _imbalanced_annotations(),
                pd.DataFrame(
                    [
                        {
                            "image_id": "img_normal",
                            "study_id": "SN0",
                            "lesion_type": "No finding",
                            "xmin": None,
                            "ymin": None,
                            "xmax": None,
                            "ymax": None,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
        train_ids = anno["image_id"].tolist()

        factors = compute_image_oversample_factors(anno, train_ids, max_dup=8)
        assert factors["img_normal"] == 1


class TestAssertValCoverage:
    def test_passes_when_every_class_above_threshold(self):
        # Build a val set where every class has at least 2 bboxes.
        from spinexr.constants import LESION_CLASSES

        rows = []
        for cls in LESION_CLASSES:
            for i in range(3):
                rows.append(
                    {
                        "image_id": f"v_{cls}_{i}",
                        "study_id": f"S_{cls}_{i}",
                        "lesion_type": cls,
                        "xmin": 0,
                        "ymin": 0,
                        "xmax": 10,
                        "ymax": 10,
                    }
                )
        anno = pd.DataFrame(rows)
        val_ids = anno["image_id"].tolist()

        counts = assert_val_coverage(anno, val_ids, min_per_class=2)
        assert all(n >= 2 for n in counts.values())

    def test_raises_when_a_class_is_missing(self):
        from spinexr.constants import LESION_CLASSES

        # Only one class present in val; the rest are at zero.
        first_cls = next(iter(LESION_CLASSES))
        anno = pd.DataFrame(
            [
                {
                    "image_id": "v0",
                    "study_id": "S0",
                    "lesion_type": first_cls,
                    "xmin": 0,
                    "ymin": 0,
                    "xmax": 10,
                    "ymax": 10,
                }
            ]
        )
        with pytest.raises(ValueError, match="Val coverage too low"):
            assert_val_coverage(anno, ["v0"], min_per_class=1)


class TestMultilabelStratification:
    """The new multilabel splitter should keep co-occurring rare classes in val.

    Setup: 24 studies, half carry only Osteophytes (head), half carry both
    Osteophytes AND Vertebral collapse (rare co-occurrence). A single-label
    stratifier on max-severity would label every co-occurring study as
    'Vertebral collapse', whereas multilabel sees both axes. Either way
    the co-occurring studies must split with the same val_fraction so the
    rare class shows up in val.
    """

    def _co_occurring_annotations(self) -> pd.DataFrame:
        rows = []
        for s in range(12):
            rows.append(
                {
                    "image_id": f"head_{s}",
                    "study_id": f"H{s:02d}",
                    "lesion_type": "Osteophytes",
                    "xmin": 0,
                    "ymin": 0,
                    "xmax": 10,
                    "ymax": 10,
                }
            )
        for s in range(12):
            for cls in ("Osteophytes", "Vertebral collapse"):
                rows.append(
                    {
                        "image_id": f"co_{s}_{cls[:3]}",
                        "study_id": f"C{s:02d}",
                        "lesion_type": cls,
                        "xmin": 0,
                        "ymin": 0,
                        "xmax": 10,
                        "ymax": 10,
                    }
                )
        return pd.DataFrame(rows)

    def test_rare_class_present_in_val(self):
        anno = self._co_occurring_annotations()
        split = split_studies(anno, val_fraction=0.25, seed=42)

        val_set = set(split["val_images"])
        val_classes = set(anno.loc[anno["image_id"].isin(val_set), "lesion_type"].unique())
        assert "Vertebral collapse" in val_classes


class TestOversamplingDefault:
    """Offline oversampling must be OFF by default.

    Duplicated lines in train.txt silently class-balance the Ultralytics
    adapter, which reads that file directly. The mmdet and HF adapters read
    COCO JSON and never see the duplication. With it on by default the
    frameworks would train on materially different class distributions of a
    46x-imbalanced dataset, which breaks the cross-framework comparison the
    experiment runner exists to make.

    The function itself is deliberately kept -- the goal is not to ban
    oversampling but to stop it applying silently and to only one framework.
    Turning it on explicitly changes splits_sha256, which is what makes the
    resulting run visibly non-comparable.
    """

    def test_split_dataset_defaults_to_no_duplication(self):
        import ast
        from pathlib import Path

        source = Path(__file__).resolve().parents[1] / "scripts" / "split_dataset.py"
        tree = ast.parse(source.read_text())
        main = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        )
        idx = main.args.args.index(next(a for a in main.args.args if a.arg == "max_oversample"))
        default_call = main.args.defaults[idx - (len(main.args.args) - len(main.args.defaults))]

        assert default_call.args[0].value == 1, (
            "max_oversample must default to 1 (oversampling off) so every "
            "adapter trains on the same data"
        )

    def test_helper_still_exists_for_explicit_opt_in(self):
        from spinexr.data.splitter import compute_image_oversample_factors

        assert callable(compute_image_oversample_factors)
