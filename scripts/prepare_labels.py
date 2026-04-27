#!/usr/bin/env python3
"""Generate YOLO labels from VinDr-SpineXR annotations.

Pipeline: Raw CSV -> normalize -> YOLO .txt files

Usage:
    python scripts/prepare_labels.py                # train + test
    python scripts/prepare_labels.py --split train  # one split only
"""

import pandas as pd
import typer

from spinexr.constants import INTERIM_DIR, RAW_DIR
from spinexr.data.annotation_parser import generate_yolo_labels
from spinexr.data.normalize import normalize_annotations

app = typer.Typer()


def _process_split(split: str) -> None:
    csv_path = RAW_DIR / "annotations" / f"{split}.csv"
    if not csv_path.exists():
        typer.echo(f"✗ {csv_path} not found. Run 'make organize' first.")
        raise typer.Exit(1)

    typer.echo(f"\n{'=' * 60}\nProcessing split: {split}\n{'=' * 60}")
    typer.echo(f"Loading annotations from {csv_path} ...")
    df = pd.read_csv(csv_path)
    typer.echo(f"  {len(df)} raw annotations for {df['image_id'].nunique()} images")

    typer.echo("\nNormalizing annotations (dedupe bboxes, collapse No-finding) ...")
    normalized = normalize_annotations(df)

    normalized_path = INTERIM_DIR / f"annotations_normalized_{split}.csv"
    normalized.to_csv(normalized_path, index=False)
    typer.echo(f"  Saved normalized annotations to {normalized_path}")

    metadata_path = INTERIM_DIR / f"metadata_{split}.csv"
    if not metadata_path.exists():
        typer.echo(f"✗ {metadata_path} not found. Run 'make convert' first.")
        raise typer.Exit(1)

    metadata = pd.read_csv(metadata_path)
    typer.echo(f"\nLoaded metadata for {len(metadata)} images")

    output_dir = INTERIM_DIR / "labels" / split
    errors_path = INTERIM_DIR / f"labels_errors_{split}.csv"
    typer.echo(f"\nGenerating YOLO labels -> {output_dir}")
    generate_yolo_labels(normalized, metadata, output_dir, errors_path=errors_path)


@app.command()
def main(
    split: str = typer.Option("all", help="Which split to process: train, test, or all"),
) -> None:
    """Generate YOLO labels from VinDr-SpineXR annotations."""
    splits = ["train", "test"] if split == "all" else [split]
    for s in splits:
        _process_split(s)
    typer.echo("\n✓ Label generation complete!")


if __name__ == "__main__":
    app()
