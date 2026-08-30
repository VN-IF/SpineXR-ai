#!/usr/bin/env python3
"""Generate train/val/test splits as path-list text files.

Outputs (under `data/splits/`):
- `train.txt`, `val.txt`, `test.txt` — one image path per line, relative
  to `data/` (which matches `path:` in `configs/data.yaml`).
- `split_info.json` — split metadata (seed, ratios, counts, study lists,
  dataset checksum) for reproducibility audits.

Why text files instead of copying images:
- VinDr-SpineXR is ~3 GB after JPG conversion. Copying split-sized
  duplicates wastes disk for no training benefit; YOLOv8 reads
  `train: <txt>` natively.
- Re-splitting with a new seed becomes a few-ms rewrite of three text
  files instead of a 30 s file copy.

The published VinDr-SpineXR test split (2077 images) is preserved
intact for paper/benchmark compatibility. We split `train_images`
(8389) internally into train/val.

Usage:
    python scripts/split_dataset.py
    python scripts/split_dataset.py --val-fraction 0.1875 --seed 7
"""

import datetime as dt
import hashlib
import json
from pathlib import Path

import pandas as pd
import typer

from spinexr.constants import (
    DATA_DIR,
    INTERIM_DIR,
    RANDOM_SEED,
    RAW_DIR,
    VAL_FRACTION,
)
from spinexr.data.splitter import (
    assert_val_coverage,
    compute_image_oversample_factors,
    split_studies,
)

app = typer.Typer()

SPLITS_DIR = DATA_DIR / "splits"


def _iterstrat_available() -> bool:
    """True if MultilabelStratifiedShuffleSplit is importable.

    Used to record which stratifier ran in `split_info.json` so a future
    run that fell back to the single-label path is identifiable from the
    metadata alone.
    """
    try:
        import iterstrat.ml_stratifiers  # noqa: F401
    except ImportError:
        return False
    return True


def _dataset_checksum() -> str | None:
    """SHA-256 of `data/raw/SHA256SUMS.txt` as a single 64-char digest.

    Returns None if the manifest is missing (pipeline not fully run).
    The manifest itself is per-file SHA-256; hashing it gives a single
    fingerprint that changes iff any source file changes.
    """
    sums_path = RAW_DIR / "SHA256SUMS.txt"
    if not sums_path.exists():
        return None
    return hashlib.sha256(sums_path.read_bytes()).hexdigest()


def _write_split_txt(path: Path, image_paths: list[str]) -> None:
    """Write one image path per line. No trailing newline if the list is empty."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(image_paths) + "\n" if image_paths else "")


def _to_train_paths(image_ids: list[str]) -> list[str]:
    return [f"interim/images/train/{i}.jpg" for i in image_ids]


def _to_train_paths_with_dup(image_ids: list[str], factors: dict[str, int]) -> list[str]:
    """Expand each path by its oversample factor, preserving order.

    Duplicates are CONSECUTIVE — Ultralytics shuffles each epoch anyway
    so the ordering is irrelevant, but a deterministic layout is easier
    to diff between split runs.
    """
    out: list[str] = []
    for img in image_ids:
        path = f"interim/images/train/{img}.jpg"
        for _ in range(max(1, factors.get(img, 1))):
            out.append(path)
    return out


def _to_test_paths(image_ids: list[str]) -> list[str]:
    return [f"interim/images/test/{i}.jpg" for i in image_ids]


def _bboxes_by_class(annotations: pd.DataFrame, image_ids: list[str]) -> dict[str, int]:
    """Count bboxes per lesion class for a given set of image_ids.

    'No finding' rows have no bbox; they are excluded from the count.
    """
    mask = annotations["image_id"].isin(set(image_ids)) & (
        annotations["lesion_type"] != "No finding"
    )
    counts = annotations.loc[mask, "lesion_type"].value_counts()
    return {k: int(v) for k, v in sorted(counts.items())}


@app.command()
def main(
    val_fraction: float = typer.Option(
        None, help="Validation fraction (defaults to VAL_FRACTION from constants.py)"
    ),
    seed: int = typer.Option(None, help="Random seed (defaults to RANDOM_SEED from constants.py)"),
    max_oversample: int = typer.Option(
        1,
        help="Max per-image duplication factor for offline class-balanced "
        "oversampling of train. Default 1 = OFF. Duplicated lines in "
        "train.txt are read only by the Ultralytics adapter, which consumes "
        "that file directly; the mmdet and HF adapters read COCO JSON and "
        "never see them. Turning this on therefore makes the frameworks "
        "train on different class distributions, which invalidates any "
        "cross-framework comparison. Class balance belongs in per-model loss "
        "weighting instead. Affects only train.txt.",
    ),
    min_val_instances: int = typer.Option(
        30, help="Fail if any lesion class has fewer than this many bboxes in val."
    ),
) -> None:
    """Generate `data/splits/{train,val,test}.txt` and `split_info.json`."""
    if val_fraction is None:
        val_fraction = VAL_FRACTION
    if seed is None:
        seed = RANDOM_SEED

    train_anno_path = INTERIM_DIR / "annotations_normalized_train.csv"
    test_anno_path = INTERIM_DIR / "annotations_normalized_test.csv"
    train_meta_path = INTERIM_DIR / "metadata_train.csv"
    test_meta_path = INTERIM_DIR / "metadata_test.csv"
    for required in (train_anno_path, test_anno_path, train_meta_path, test_meta_path):
        if not required.exists():
            typer.echo(f"✗ {required} not found. Run earlier pipeline steps first.")
            raise typer.Exit(1)

    train_annotations = pd.read_csv(train_anno_path)
    test_annotations = pd.read_csv(test_anno_path)
    train_metadata = pd.read_csv(train_meta_path)
    test_metadata = pd.read_csv(test_meta_path)

    typer.echo(
        f"Loaded {len(train_metadata)} train images, {len(test_metadata)} test images "
        f"(seed={seed}, val_fraction={val_fraction})."
    )

    typer.echo("\nSplitting train_images by study_id (stratified by primary lesion) ...")
    split = split_studies(train_annotations, val_fraction=val_fraction, seed=seed)

    # Defensive filter: drop image_ids that are in annotations but not on disk.
    on_disk_train = set(train_metadata["image_id"].astype(str))
    train_images = [i for i in split["train_images"] if i in on_disk_train]
    val_images = [i for i in split["val_images"] if i in on_disk_train]
    dropped_train = len(split["train_images"]) - len(train_images)
    dropped_val = len(split["val_images"]) - len(val_images)
    if dropped_train or dropped_val:
        typer.echo(
            f"⚠ Dropped {dropped_train} train + {dropped_val} val images "
            f"(in annotations but missing on disk — likely failed DICOM conversion)"
        )

    test_image_ids = sorted(test_metadata["image_id"].astype(str).tolist())
    test_study_ids = sorted(test_annotations["study_id"].unique().tolist())

    # Hard-fail BEFORE writing any file: a low-coverage val set silently
    # degrades the per-class watch list during training, which is exactly
    # the metric we trust most for rare classes (Vertebral collapse,
    # Foraminal stenosis). Recover by trying a different seed.
    val_class_counts = assert_val_coverage(
        train_annotations, val_images, min_per_class=min_val_instances
    )

    # Offline class-balanced oversampling — only affects train.txt.
    oversample_factors = compute_image_oversample_factors(
        train_annotations, train_images, max_dup=max_oversample
    )
    train_paths = _to_train_paths_with_dup(train_images, oversample_factors)
    n_train_lines = len(train_paths)
    n_train_unique = len(train_images)
    dup_summary = {
        f"{k}x": int((pd.Series(list(oversample_factors.values())) == k).sum())
        for k in sorted(set(oversample_factors.values()))
    }

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    _write_split_txt(SPLITS_DIR / "train.txt", train_paths)
    _write_split_txt(SPLITS_DIR / "val.txt", _to_train_paths(val_images))
    _write_split_txt(SPLITS_DIR / "test.txt", _to_test_paths(test_image_ids))

    n_total = len(train_images) + len(val_images) + len(test_image_ids)
    info = {
        "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "seed": seed,
        "val_fraction_within_published_train": val_fraction,
        "stratification": "multilabel" if _iterstrat_available() else "single_label_max_severity",
        "max_oversample": max_oversample,
        "min_val_instances": min_val_instances,
        "train_oversample_summary": {
            "n_unique_images": n_train_unique,
            "n_lines_after_dup": n_train_lines,
            "factor_histogram": dup_summary,
        },
        "val_bboxes_per_class": val_class_counts,
        "n_images": {
            "train": len(train_images),
            "val": len(val_images),
            "test": len(test_image_ids),
        },
        "n_studies": {
            "train": len(split["train_studies"]),
            "val": len(split["val_studies"]),
            "test": len(test_study_ids),
        },
        "ratio": {
            "train": round(len(train_images) / n_total, 4) if n_total else 0.0,
            "val": round(len(val_images) / n_total, 4) if n_total else 0.0,
            "test": round(len(test_image_ids) / n_total, 4) if n_total else 0.0,
        },
        "dataset_checksum_sha256": _dataset_checksum(),
        "bboxes_by_class": {
            "train": _bboxes_by_class(train_annotations, train_images),
            "val": _bboxes_by_class(train_annotations, val_images),
            "test": _bboxes_by_class(test_annotations, test_image_ids),
        },
        "studies": {
            "train": split["train_studies"],
            "val": split["val_studies"],
            "test": test_study_ids,
        },
    }
    (SPLITS_DIR / "split_info.json").write_text(json.dumps(info, indent=2))

    typer.echo("\n✓ Splits written to data/splits/:")
    typer.echo(
        f"  train.txt: {n_train_unique} unique images -> {n_train_lines} lines "
        f"(oversample factors: {dup_summary}; "
        f"{info['n_studies']['train']} studies, ratio={info['ratio']['train']:.4f})"
    )
    typer.echo(
        f"  val.txt:   {info['n_images']['val']} images "
        f"({info['n_studies']['val']} studies, ratio={info['ratio']['val']:.4f})"
    )
    typer.echo(
        f"  test.txt:  {info['n_images']['test']} images "
        f"({info['n_studies']['test']} studies, ratio={info['ratio']['test']:.4f})"
    )
    typer.echo(f"  stratification: {info['stratification']}")
    typer.echo(f"  val bboxes per class: {val_class_counts}")
    typer.echo(f"  split_info.json: {SPLITS_DIR / 'split_info.json'}")


if __name__ == "__main__":
    app()
