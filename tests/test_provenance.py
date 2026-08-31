"""A preprocessing change must be visible to the comparison rules.

`splits_sha256` hashes the path LIST. Re-run conversion with a different CLAHE
clip limit and every split file is byte-identical while every image behind it
has changed, so two runs on visibly different data would compare as though
they shared a dataset. This is the gap that opens the moment anyone
experiments with preprocessing.
"""

import json

from PIL import Image

from spinexr.data.provenance import (
    SAMPLE_SIZE,
    content_hash,
    read_fingerprint,
    write_fingerprint,
)


def _images(root, n, colour=0):
    images = root / "images" / "train"
    images.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        Image.new("L", (40, 20), color=(colour + i) % 256).save(images / f"img{i:04d}.jpg")
    return root


class TestContentHash:
    def test_same_directory_hashes_the_same_twice(self, tmp_dir):
        _images(tmp_dir, 8)

        assert content_hash(tmp_dir / "images") == content_hash(tmp_dir / "images")

    def test_changed_pixels_change_the_hash(self, tmp_dir):
        _images(tmp_dir, 8)
        before = content_hash(tmp_dir / "images")

        Image.new("L", (40, 20), color=255).save(tmp_dir / "images" / "train" / "img0000.jpg")

        assert content_hash(tmp_dir / "images") != before

    def test_a_renamed_file_changes_the_hash(self, tmp_dir):
        """Paths go into the digest, so reordering or renaming is caught too."""
        _images(tmp_dir, 8)
        before = content_hash(tmp_dir / "images")

        train = tmp_dir / "images" / "train"
        (train / "img0000.jpg").rename(train / "zzz.jpg")

        assert content_hash(tmp_dir / "images") != before

    def test_sampling_is_deterministic_above_the_sample_size(self, tmp_dir):
        """More files than SAMPLE_SIZE: the chosen subset must not vary."""
        _images(tmp_dir, SAMPLE_SIZE * 3)

        assert content_hash(tmp_dir / "images") == content_hash(tmp_dir / "images")


class TestFingerprintFile:
    def test_records_parameters_and_hash(self, tmp_dir):
        _images(tmp_dir, 5)

        path = write_fingerprint(tmp_dir, {"clahe_clip_limit": 2.0, "channels": 1})
        data = json.loads(path.read_text())

        assert data["params"]["clahe_clip_limit"] == 2.0
        assert data["n_images"] == 5
        assert len(data["content_sha256"]) == 64

    def test_different_clahe_settings_produce_different_fingerprints(self, tmp_dir):
        """The whole point: a parameter change is detectable even if, by
        coincidence, the sampled pixels came out identical."""
        _images(tmp_dir, 5)
        a = json.loads(write_fingerprint(tmp_dir, {"clahe_clip_limit": 2.0}).read_text())
        b = json.loads(write_fingerprint(tmp_dir, {"clahe_clip_limit": 4.0}).read_text())

        assert a != b

    def test_read_returns_none_when_conversion_predates_fingerprinting(self, tmp_dir):
        assert read_fingerprint(tmp_dir) is None

    def test_read_returns_none_on_a_corrupt_file_rather_than_raising(self, tmp_dir):
        (tmp_dir / "preprocessing.json").write_text("{ not json")

        assert read_fingerprint(tmp_dir) is None
