#!/usr/bin/env python3
"""Validate the processed YOLO dataset.

Usage:
    python scripts/validate_data.py
"""

import sys

import typer

from spinexr.constants import DATA_DIR
from spinexr.data.validate import validate_dataset

app = typer.Typer()


@app.command()
def main() -> None:
    """Validate the dataset (path-list splits + label content) for training readiness."""
    splits_dir = DATA_DIR / "splits"
    if not splits_dir.exists():
        typer.echo(f"✗ {splits_dir} not found. Run 'make split' first.")
        raise typer.Exit(1)

    success = validate_dataset(DATA_DIR)
    if not success:
        typer.echo("\n✗ Validation FAILED. Fix errors before training.")
        sys.exit(1)
    else:
        typer.echo("\n✓ Dataset is ready for training!")


if __name__ == "__main__":
    app()
