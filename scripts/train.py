#!/usr/bin/env python3
"""Train a SpineXR detection pipeline.

There is no default pipeline — you must pass --config so that the run on
disk is unambiguously attributable to ONE of the three benchmarked
pipelines. Prefer the make targets which embed this choice:

    make train-baseline      # Sparse R-CNN  (MICCAI 2021 reference)
    make train-yolo11s-p2    # YOLO11s + P2  (small-object challenger)
    make train-rt-detr       # RT-DETR-l     (transformer challenger)

Direct invocation:

    python scripts/train.py --config configs/train_yolo11s_p2.yaml
    python scripts/train.py --config configs/train_rt_detr.yaml --resume
    python scripts/train.py --config configs/train_rt_detr.yaml --prototype
"""

from pathlib import Path

import typer

app = typer.Typer()


@app.command()
def main(
    config: Path = typer.Option(
        ...,
        "--config",
        "-c",
        help="Pipeline config YAML (required). One of configs/train_*.yaml.",
    ),
    prototype: bool = typer.Option(
        False,
        help="Toolchain smoke (YOLO11s, 50 epochs, 500-image subset) — uses seed/data from --config.",
    ),
    resume: bool = typer.Option(False, help="Resume from last checkpoint"),
    weights: Path | None = typer.Option(
        None,
        help="Checkpoint .pt path for --resume (default: auto-detect runs/<name>/weights/last.pt)",
    ),
) -> None:
    """Run the training pipeline defined by --config."""
    if not config.exists():
        typer.echo(f"❌ Config not found: {config}", err=True)
        raise typer.Exit(code=2)

    typer.echo(f"🌱 Seed will be loaded from {config}")

    if prototype:
        typer.echo("🚀 Prototype mode: YOLO11s toolchain smoke, 50 epochs")
        from spinexr.training.train import train_prototype

        train_prototype(config_path=config)
    else:
        typer.echo(f"🚀 Training from config: {config}")
        from spinexr.training.train import train_model

        train_model(config, resume=resume, weights=weights)

    typer.echo("\n✓ Training complete! Check runs/ for results.")


if __name__ == "__main__":
    app()
