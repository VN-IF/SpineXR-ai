#!/usr/bin/env python3
"""Generate YOLO labels from VinDr-SpineXR annotations.

Pipeline: Raw CSV -> Consensus merge -> YOLO .txt files

Usage:
    python scripts/prepare_labels.py
    python scripts/prepare_labels.py --split train
"""

import pandas as pd
import typer

from spinexr.constants import INTERIM_DIR, RAW_DIR
from spinexr.data.annotation_parser import generate_yolo_labels
from spinexr.data.consensus import merge_annotations

app = typer.Typer()


@app.command()
def main(
    split: str = typer.Option("train", help="Which split to process: train or test"),
) -> None:
    """Generate YOLO labels from VinDr-SpineXR annotations."""
    # Load raw annotations
    csv_path = RAW_DIR / "annotations" / f"{split}.csv"
    if not csv_path.exists():
        typer.echo(f"✗ {csv_path} not found. Run 'make organize' first.")
        raise typer.Exit(1)

    typer.echo(f"Loading annotations from {csv_path} ...")
    df = pd.read_csv(csv_path)
    typer.echo(f"  {len(df)} raw annotations for {df['image_id'].nunique()} images")

    # Normalize per-image annotations (each VinDr image has exactly one rad_id)
    typer.echo("\nNormalizing annotations (dedupe bboxes, collapse No-finding) ...")
    consensus = merge_annotations(df)

    # Save consensus for reference
    consensus_path = INTERIM_DIR / f"annotations_consensus_{split}.csv"
    consensus.to_csv(consensus_path, index=False)
    typer.echo(f"  Saved consensus to {consensus_path}")

    # Load metadata (DICOM dimensions)
    metadata_path = INTERIM_DIR / f"metadata_{split}.csv"
    if not metadata_path.exists():
        typer.echo(f"✗ {metadata_path} not found. Run 'make convert' first.")
        raise typer.Exit(1)

    metadata = pd.read_csv(metadata_path)
    typer.echo(f"\nLoaded metadata for {len(metadata)} images")

    # Generate YOLO labels
    output_dir = INTERIM_DIR / "labels" / split
    typer.echo(f"\nGenerating YOLO labels -> {output_dir}")
    generate_yolo_labels(consensus, metadata, output_dir)

    typer.echo("\n✓ Label generation complete!")


if __name__ == "__main__":
    app()
