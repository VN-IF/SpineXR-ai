#!/usr/bin/env python3
"""Evaluate a trained SpineXR model on val or test split.

Usage:
    python scripts/evaluate.py                                          # val, best.pt
    python scripts/evaluate.py --split test                             # official test
    python scripts/evaluate.py --weights runs/spinexr_yolo11s/weights/best.pt
    python scripts/evaluate.py --no-augment                             # disable TTA
"""

import json
from pathlib import Path

import typer

from spinexr.constants import CONFIGS_DIR, RUNS_DIR
from spinexr.training.evaluate import evaluate_model

app = typer.Typer()


@app.command()
def main(
    weights: Path = typer.Option(
        RUNS_DIR / "spinexr_yolo11s" / "weights" / "best.pt",
        help="Path to weights .pt file.",
    ),
    data: Path = typer.Option(CONFIGS_DIR / "data.yaml", help="Dataset YAML."),
    split: str = typer.Option("val", help="Split: val or test."),
    conf: float = typer.Option(0.001, help="Confidence threshold (low for fair mAP)."),
    iou: float = typer.Option(0.6, help="NMS IoU threshold."),
    augment: bool = typer.Option(True, help="Test-time augmentation."),
    out: Path | None = typer.Option(
        None,
        help="Optional JSON path to dump metrics. Defaults to runs/<weights_dir>/eval_<split>.json.",
    ),
) -> None:
    """Evaluate a SpineXR YOLO checkpoint."""
    if not weights.exists():
        typer.echo(f"✗ Weights not found: {weights}")
        raise typer.Exit(1)

    metrics = evaluate_model(
        weights_path=weights,
        data_yaml=str(data),
        split=split,
        conf=conf,
        iou=iou,
        augment=augment,
    )

    if out is None:
        out = weights.parent.parent / f"eval_{split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2))
    typer.echo(f"\n✓ Metrics written to {out}")


if __name__ == "__main__":
    app()
