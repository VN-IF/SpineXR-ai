#!/usr/bin/env python3
"""Split the training dataset into train/val sets.

Usage:
    python scripts/split_dataset.py
"""

import typer
import pandas as pd

from spinexr.constants import INTERIM_DIR, PROCESSED_DIR
from spinexr.data.splitter import split_train_val

app = typer.Typer()


@app.command()
def main(
    val_fraction: float = typer.Option(0.2, help="Validation set fraction"),
    seed: int = typer.Option(42, help="Random seed"),
) -> None:
    """Split train images into train/val by study_id."""
    # Load consensus annotations
    consensus_path = INTERIM_DIR / "annotations_consensus_train.csv"
    if not consensus_path.exists():
        typer.echo(f"✗ {consensus_path} not found. Run 'make labels' first.")
        raise typer.Exit(1)

    annotations = pd.read_csv(consensus_path)

    images_dir = INTERIM_DIR / "images" / "train"
    labels_dir = INTERIM_DIR / "labels" / "train"

    if not images_dir.exists():
        typer.echo(f"✗ {images_dir} not found. Run 'make convert' first.")
        raise typer.Exit(1)

    split_train_val(annotations, images_dir, labels_dir, PROCESSED_DIR, val_fraction, seed)

    # Also copy test set to processed
    import shutil
    test_img_src = INTERIM_DIR / "images" / "test"
    test_img_dst = PROCESSED_DIR / "images" / "test"
    if test_img_src.exists() and not any(test_img_dst.glob("*.jpg")):
        typer.echo("\nCopying test images to processed/ ...")
        test_img_dst.mkdir(parents=True, exist_ok=True)
        for f in test_img_src.glob("*.jpg"):
            shutil.copy2(str(f), str(test_img_dst / f.name))
        typer.echo(f"  Copied {len(list(test_img_dst.glob('*.jpg')))} test images")

    typer.echo("\n✓ Dataset split complete!")


if __name__ == "__main__":
    app()
