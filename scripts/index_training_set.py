#!/usr/bin/env python3
"""Index the training set into Pinecone (AI-12).

Thin wrapper around `modal run src/modal_app/indexer.py::index_training_set` so
the script lives in the conventional scripts/ folder. All real logic lives in
src/modal_app/indexer.py (Modal app definition, parallel batch dispatch).

Prerequisites — run once before the first index:
    modal run src/modal_app/indexer.py::upload_images \\
        --images-dir data/interim/images/train

Usage:
    python scripts/index_training_set.py
    python scripts/index_training_set.py --batch-size 100
    python scripts/index_training_set.py \\
        --annotations-csv data/interim/annotations_normalized_train.csv \\
        --splits-file data/splits/train.txt
"""

import subprocess
import sys

import typer

MODAL_ENTRYPOINT = "src/modal_app/indexer.py::index_training_set"

app = typer.Typer(add_completion=False)


@app.command()
def main(
    annotations_csv: str = typer.Option(
        "data/interim/annotations_normalized_train.csv",
        help="Normalized annotations CSV (study_id, image_id, lesion_type, ...).",
    ),
    splits_file: str = typer.Option(
        "data/splits/train.txt",
        help="Train split file — one JPG path per line.",
    ),
    batch_size: int = typer.Option(
        100,
        help="Vectors per Pinecone upsert batch. 100 is the serverless cap.",
    ),
) -> None:
    """Dispatch the Modal indexing job."""
    cmd = [
        "modal",
        "run",
        MODAL_ENTRYPOINT,
        "--annotations-csv",
        annotations_csv,
        "--splits-file",
        splits_file,
        "--batch-size",
        str(batch_size),
    ]
    typer.echo(f"$ {' '.join(cmd)}")
    sys.exit(subprocess.run(cmd, check=False).returncode)


if __name__ == "__main__":
    app()
