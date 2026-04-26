#!/usr/bin/env python3
"""Split the training dataset into train/val sets.

Usage:
    python scripts/split_dataset.py
"""

import shutil

import pandas as pd
import typer
import yaml
from tqdm import tqdm

from spinexr.constants import CONFIGS_DIR, INTERIM_DIR, PROCESSED_DIR, RANDOM_SEED
from spinexr.data.splitter import split_train_val

app = typer.Typer()


def _default_seed() -> int:
    """Load seed from configs/train.yaml, fallback to RANDOM_SEED constant."""
    train_config = CONFIGS_DIR / "train.yaml"
    if train_config.exists():
        with open(train_config) as f:
            config = yaml.safe_load(f) or {}
        return int(config.get("seed", RANDOM_SEED))
    return RANDOM_SEED


@app.command()
def main(
    val_fraction: float = typer.Option(0.2, help="Validation set fraction"),
    seed: int = typer.Option(None, help="Random seed (defaults to seed from configs/train.yaml)"),
) -> None:
    """Split train images into train/val by study_id."""
    if seed is None:
        seed = _default_seed()

    # Load normalized annotations
    annotations_path = INTERIM_DIR / "annotations_normalized_train.csv"
    if not annotations_path.exists():
        typer.echo(f"✗ {annotations_path} not found. Run 'make labels' first.")
        raise typer.Exit(1)

    annotations = pd.read_csv(annotations_path)

    images_dir = INTERIM_DIR / "images" / "train"
    labels_dir = INTERIM_DIR / "labels" / "train"

    if not images_dir.exists():
        typer.echo(f"✗ {images_dir} not found. Run 'make convert' first.")
        raise typer.Exit(1)

    split_train_val(annotations, images_dir, labels_dir, PROCESSED_DIR, val_fraction, seed)

    # Also copy test set (images + labels) to processed/
    test_img_src = INTERIM_DIR / "images" / "test"
    test_img_dst = PROCESSED_DIR / "images" / "test"
    if test_img_src.exists() and not any(test_img_dst.glob("*.jpg")):
        test_img_dst.mkdir(parents=True, exist_ok=True)
        test_files = sorted(test_img_src.glob("*.jpg"))
        for f in tqdm(test_files, desc="Copying test images", unit="file"):
            shutil.copy2(str(f), str(test_img_dst / f.name))
        typer.echo(f"  Copied {len(test_files)} test images")

    test_lbl_src = INTERIM_DIR / "labels" / "test"
    test_lbl_dst = PROCESSED_DIR / "labels" / "test"
    if test_lbl_src.exists() and not any(test_lbl_dst.glob("*.txt")):
        test_lbl_dst.mkdir(parents=True, exist_ok=True)
        label_files = sorted(test_lbl_src.glob("*.txt"))
        for f in tqdm(label_files, desc="Copying test labels", unit="file"):
            shutil.copy2(str(f), str(test_lbl_dst / f.name))
        typer.echo(f"  Copied {len(label_files)} test labels")

    typer.echo("\n✓ Dataset split complete!")


if __name__ == "__main__":
    app()
