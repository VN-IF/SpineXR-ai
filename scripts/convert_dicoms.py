#!/usr/bin/env python3
"""Convert VinDr-SpineXR DICOM files to CLAHE-enhanced JPG images.

Usage:
    python scripts/convert_dicoms.py                    # Convert all
    python scripts/convert_dicoms.py --n-samples 500    # Convert first 500 (Week 1)
    python scripts/convert_dicoms.py --split train      # Convert only train split
"""

import typer

from spinexr.constants import (
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID,
    DEFAULT_IMAGE_SIZE,
    INTERIM_DIR,
    JPEG_QUALITY,
    RAW_DIR,
)
from spinexr.data.dicom_converter import convert_directory
from spinexr.data.provenance import write_fingerprint

app = typer.Typer()


@app.command()
def main(
    split: str = typer.Option("all", help="Which split to convert: train, test, or all"),
    n_samples: int | None = typer.Option(None, help="Limit number of files (for prototyping)"),
    target_size: int = typer.Option(DEFAULT_IMAGE_SIZE, help="Target longest side in pixels"),
    workers: int | None = typer.Option(
        None, help="Parallel worker processes (default: os.cpu_count(), set 1 for sequential)"
    ),
) -> None:
    """Convert DICOM files to CLAHE-enhanced JPG."""
    splits = ["train", "test"] if split == "all" else [split]

    for s in splits:
        input_dir = RAW_DIR / f"{s}_images"
        output_dir = INTERIM_DIR / "images" / s
        metadata_path = INTERIM_DIR / f"metadata_{s}.csv"

        if not input_dir.exists():
            typer.echo(f"✗ {input_dir} does not exist. Run 'make organize' first.")
            raise typer.Exit(1)

        typer.echo(f"\n{'=' * 60}")
        typer.echo(f"Converting {s} split: {input_dir}")
        typer.echo(f"Output: {output_dir}")
        typer.echo(f"{'=' * 60}")

        convert_directory(input_dir, output_dir, metadata_path, target_size, n_samples, workers)

    # Fingerprint the result. Without it a preprocessing change is invisible to
    # every downstream comparison: split files list PATHS, so they stay
    # byte-identical while the pixels behind them change, and two runs on
    # visibly different data compare as though they shared a dataset.
    fingerprint = write_fingerprint(
        INTERIM_DIR,
        {
            "target_size": target_size,
            "clahe_clip_limit": CLAHE_CLIP_LIMIT,
            "clahe_tile_grid": list(CLAHE_TILE_GRID),
            "jpeg_quality": JPEG_QUALITY,
            "channels": 1,
        },
    )
    typer.echo(f"✓ Preprocessing fingerprint: {fingerprint}")
    typer.echo("\n✓ DICOM conversion complete!")


if __name__ == "__main__":
    app()
