#!/usr/bin/env python3
"""Train YOLOv8 model for SpineXR.

Usage:
    python scripts/train.py                                    # Full training
    python scripts/train.py --prototype                        # Quick YOLOv8n run
    python scripts/train.py --resume                           # Resume last run
    python scripts/train.py --resume --weights path/to/last.pt # Resume explicit ckpt
"""

from pathlib import Path

import typer

from spinexr.constants import CONFIGS_DIR

app = typer.Typer()


@app.command()
def main(
    config: Path = typer.Option(CONFIGS_DIR / "train.yaml", help="Training config YAML"),
    prototype: bool = typer.Option(False, help="Quick prototype run (YOLOv8n, 50 epochs)"),
    resume: bool = typer.Option(False, help="Resume from last checkpoint"),
    weights: Path | None = typer.Option(
        None,
        help="Checkpoint .pt path for --resume (default: auto-detect runs/<name>/weights/last.pt)",
    ),
) -> None:
    """Train YOLOv8 for spine X-ray abnormality detection."""
    if prototype:
        typer.echo(f"🌱 Prototype uses seed/data from {config}")
    else:
        typer.echo(f"🌱 Seed will be loaded from {config}")

    if prototype:
        typer.echo("🚀 Prototype mode: YOLOv8n, 50 epochs")
        from spinexr.training.train import train_prototype

        train_prototype(config_path=config)
    else:
        typer.echo(f"🚀 Training from config: {config}")
        from spinexr.training.train import train_model

        train_model(config, resume=resume, weights=weights)

    typer.echo("\n✓ Training complete! Check runs/ for results.")


if __name__ == "__main__":
    app()
