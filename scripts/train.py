#!/usr/bin/env python3
"""Train YOLOv8 model for SpineXR.

Usage:
    python scripts/train.py                          # Full training from configs/train.yaml
    python scripts/train.py --prototype              # Quick run on subset (Week 1)
    python scripts/train.py --resume                 # Resume interrupted training
"""

from pathlib import Path

import typer
import yaml

from spinexr.constants import CONFIGS_DIR, RANDOM_SEED
from spinexr.utils import set_seed

app = typer.Typer()


def _load_seed(config_path: Path) -> int:
    """Load seed from training config, fallback to RANDOM_SEED constant."""
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f) or {}
        return int(config.get("seed", RANDOM_SEED))
    return RANDOM_SEED


@app.command()
def main(
    config: Path = typer.Option(CONFIGS_DIR / "train.yaml", help="Training config file"),
    prototype: bool = typer.Option(False, help="Quick prototype training (YOLOv8n, 50 epochs)"),
    resume: bool = typer.Option(False, help="Resume from last checkpoint"),
) -> None:
    """Train YOLOv8 for spine X-ray abnormality detection."""
    seed = _load_seed(config)
    set_seed(seed)
    typer.echo(f"🌱 Random seed set to {seed}")

    if prototype:
        typer.echo("🚀 Prototype mode: YOLOv8n, 50 epochs")
        from spinexr.training.train import train_prototype
        train_prototype()
    else:
        typer.echo(f"🚀 Training from config: {config}")
        from spinexr.training.train import train_model
        train_model(config, resume=resume)

    typer.echo("\n✓ Training complete! Check runs/ for results.")


if __name__ == "__main__":
    app()
