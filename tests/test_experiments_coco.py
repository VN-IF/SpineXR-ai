"""COCO ground truth: id stability, class convention, cache invalidation."""

import json

from PIL import Image

from spinexr.constants import CLASS_NAMES
from spinexr.experiments.coco import build_coco_gt, get_or_build, image_id_for

# Deliberately non-square: a square fixture would hide any width/height swap.
IMG_W, IMG_H = 200, 100


def _make_split(root, stems, labels):
    """Materialise a tiny YOLO dataset with real JPGs, return the split file.

    `stems` may repeat — train.txt legitimately carries duplicate lines when
    offline oversampling is on, and the GT builder must collapse them.
    """
    images_dir = root / "interim" / "images" / "train"
    labels_dir = root / "interim" / "labels" / "train"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    for stem in set(stems):
        Image.new("L", (IMG_W, IMG_H), color=0).save(images_dir / f"{stem}.jpg")
    for stem, text in labels.items():
        (labels_dir / f"{stem}.txt").write_text(text)

    splits = root / "splits"
    splits.mkdir(parents=True, exist_ok=True)
    lines = [f"interim/images/train/{stem}.jpg" for stem in stems]
    (splits / "train.txt").write_text("\n".join(lines) + "\n")
    return splits / "train.txt"


class TestImageId:
    def test_is_a_positive_int(self):
        assert image_id_for("interim/images/train/a.jpg") > 0

    def test_is_stable_across_calls(self):
        path = "interim/images/train/a.jpg"
        assert image_id_for(path) == image_id_for(path)

    def test_differs_between_paths(self):
        assert image_id_for("a/b.jpg") != image_id_for("a/c.jpg")

    def test_does_not_depend_on_line_order(self):
        """Regression guard: ids must not come from position in the split file."""
        forward = [image_id_for(p) for p in ["a.jpg", "b.jpg"]]
        reverse = [image_id_for(p) for p in ["b.jpg", "a.jpg"]]

        assert set(forward) == set(reverse)

    def test_fits_in_int64(self):
        """pycocotools serialises ids as integers; overflow would corrupt matching."""
        assert image_id_for("interim/images/train/a.jpg") < 2**63


class TestBuildGroundTruth:
    def test_category_ids_are_zero_based_and_named_from_classes_yaml(self, tmp_dir):
        split = _make_split(tmp_dir, ["a"], {"a": "0 0.5 0.5 0.2 0.4\n"})

        gt = build_coco_gt(split, data_root=tmp_dir)

        ids = [c["id"] for c in gt["categories"]]
        assert min(ids) == 0
        assert len(ids) == len(CLASS_NAMES)
        assert gt["categories"][0]["name"] == CLASS_NAMES[0]
        assert gt["annotations"][0]["category_id"] == 0

    def test_bbox_is_absolute_xywh(self, tmp_dir):
        """YOLO normalised cx,cy,w,h -> COCO absolute x,y,w,h on a 200x100 image."""
        split = _make_split(tmp_dir, ["a"], {"a": "0 0.5 0.5 0.5 0.5\n"})

        gt = build_coco_gt(split, data_root=tmp_dir)

        assert gt["annotations"][0]["bbox"] == [50.0, 25.0, 100.0, 50.0]
        assert gt["annotations"][0]["area"] == 5000.0

    def test_image_dimensions_are_not_transposed(self, tmp_dir):
        split = _make_split(tmp_dir, ["a"], {})

        gt = build_coco_gt(split, data_root=tmp_dir)

        assert (gt["images"][0]["width"], gt["images"][0]["height"]) == (IMG_W, IMG_H)

    def test_duplicate_lines_yield_one_image_and_one_annotation(self, tmp_dir):
        """train.txt may carry repeated paths from oversampling; GT must dedupe."""
        split = _make_split(tmp_dir, ["a", "a", "a"], {"a": "0 0.5 0.5 0.2 0.4\n"})

        gt = build_coco_gt(split, data_root=tmp_dir)

        assert len(gt["images"]) == 1
        assert len(gt["annotations"]) == 1

    def test_image_with_no_label_file_is_kept_as_a_negative(self, tmp_dir):
        """Dropping negatives would flatter every model's precision."""
        split = _make_split(tmp_dir, ["a"], {})

        gt = build_coco_gt(split, data_root=tmp_dir)

        assert len(gt["images"]) == 1
        assert gt["annotations"] == []

    def test_annotation_ids_are_unique(self, tmp_dir):
        split = _make_split(
            tmp_dir,
            ["a", "b"],
            {"a": "0 0.5 0.5 0.2 0.4\n1 0.2 0.2 0.1 0.1\n", "b": "2 0.5 0.5 0.2 0.4\n"},
        )

        gt = build_coco_gt(split, data_root=tmp_dir)

        ids = [a["id"] for a in gt["annotations"]]
        assert len(ids) == len(set(ids)) == 3


class TestCache:
    def test_cache_key_changes_when_the_split_changes(self, tmp_dir):
        split = _make_split(tmp_dir, ["a", "b"], {"a": "0 0.5 0.5 0.2 0.4\n"})
        splits_dir = split.parent

        first = get_or_build("train", splits_dir=splits_dir, data_root=tmp_dir)
        split.write_text("interim/images/train/a.jpg\n")
        second = get_or_build("train", splits_dir=splits_dir, data_root=tmp_dir)

        assert first != second
        assert first.exists() and second.exists()

    def test_second_call_reuses_the_cached_file(self, tmp_dir):
        split = _make_split(tmp_dir, ["a"], {"a": "0 0.5 0.5 0.2 0.4\n"})
        splits_dir = split.parent

        first = get_or_build("train", splits_dir=splits_dir, data_root=tmp_dir)
        stamp = first.stat().st_mtime_ns
        again = get_or_build("train", splits_dir=splits_dir, data_root=tmp_dir)

        assert again == first
        assert again.stat().st_mtime_ns == stamp
        assert json.loads(again.read_text())["images"]
