"""Fingerprint the converted images, so a preprocessing change is visible.

A run's manifest records `splits_sha256`, but a split file lists PATHS. Re-run
`make convert` with a different CLAHE clip limit, or a different channel
layout, and every split file is byte-identical while every image behind it has
changed. Two runs trained on visibly different data would then compare as if
they shared a dataset, and the split-mismatch rule would stay silent.

That gap opens the moment anyone experiments with preprocessing, which is
exactly what the class-size analysis argues for: CLAHE is a LOCAL histogram
equalisation, so it removes the global intensity relationships that define
Vertebral collapse and Spondylolisthesis -- two of the weakest classes, and
the two with 0% of their boxes in COCO's "small" bucket.

So: record the parameters that produced the images, plus a hash over a
deterministic sample of the output, and let the manifest carry it.
"""

import hashlib
import json
from pathlib import Path

FINGERPRINT_FILENAME = "preprocessing.json"

# Files hashed to detect a content change. Hashing all 10,466 images would cost
# minutes on every run for no extra signal: a preprocessing change alters all
# of them, not a sampled few. Sampling is deterministic (sorted, evenly
# spaced), so the same directory always yields the same fingerprint.
SAMPLE_SIZE = 64


def _sample_paths(images_dir: Path) -> list[Path]:
    """Evenly spaced files from the sorted listing. Deterministic by construction."""
    all_images = sorted(images_dir.rglob("*.jpg")) + sorted(images_dir.rglob("*.png"))
    all_images = sorted(all_images)
    if len(all_images) <= SAMPLE_SIZE:
        return all_images
    step = len(all_images) / SAMPLE_SIZE
    return [all_images[int(i * step)] for i in range(SAMPLE_SIZE)]


def content_hash(images_dir: Path) -> str:
    """sha256 over a deterministic sample of converted images.

    The relative path goes into the digest alongside the bytes, so renaming or
    reordering files is caught too, not only a change in pixel values.
    """
    digest = hashlib.sha256()
    images_dir = Path(images_dir)
    for path in _sample_paths(images_dir):
        digest.update(path.relative_to(images_dir).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def write_fingerprint(interim_dir: Path, params: dict) -> Path:
    """Record conversion parameters and a content hash next to the images."""
    interim_dir = Path(interim_dir)
    images_dir = interim_dir / "images"
    fingerprint = {
        "params": params,
        "n_images": sum(1 for _ in images_dir.rglob("*.jpg"))
        + sum(1 for _ in images_dir.rglob("*.png")),
        "sample_size": SAMPLE_SIZE,
        "content_sha256": content_hash(images_dir),
    }
    out = interim_dir / FINGERPRINT_FILENAME
    out.write_text(json.dumps(fingerprint, indent=2, sort_keys=True))
    return out


def read_fingerprint(interim_dir: Path) -> dict | None:
    """Return the recorded fingerprint, or None if conversion predates it."""
    path = Path(interim_dir) / FINGERPRINT_FILENAME
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
