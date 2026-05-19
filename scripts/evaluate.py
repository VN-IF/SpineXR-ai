#!/usr/bin/env python3
"""Evaluate a trained SpineXR model on val or test split.

Closes acceptance criteria of issue #8 (Phase 2 — Model Training):
    - Global mAP@0.5, mAP@0.5:0.95, Precision, Recall.
    - Per-class AP@0.5, AP@0.5:0.95, Precision, Recall, GT bbox count.
    - Confusion matrix dumped into the JSON.
    - 10 sample images with GT/pred overlays (--no-visualize to skip).
    - JSON saved to results/eval_<run_id>_<split>.json for cross-run diffing.
    - Terminal summary + AP@0.5 < 0.3 weak-class flag.

Usage:
    python scripts/evaluate.py                                          # val, best.pt
    python scripts/evaluate.py --split test                             # official test
    python scripts/evaluate.py --weights runs/spinexr_yolo11s_v2/weights/best.pt
    python scripts/evaluate.py --no-augment                             # disable TTA
    python scripts/evaluate.py --no-visualize                           # skip sample images
"""

import json
from pathlib import Path

import typer

from spinexr.constants import CONFIGS_DIR, PROJECT_ROOT
from spinexr.training.evaluate import evaluate_model, visualize_predictions

app = typer.Typer()


def _run_id_from_weights(weights: Path) -> str:
    """Derive a stable run identifier from the weights path.

    Convention: weights live at `runs/<run_name>/weights/<file>.pt`, so the
    grand-parent directory name is the run id. Falls back to the file stem
    when the path does not match that layout.
    """
    try:
        return weights.parent.parent.name or weights.stem
    except (AttributeError, IndexError):
        return weights.stem


@app.command()
def main(
    weights: Path = typer.Option(
        ...,
        "--weights",
        "-w",
        help=(
            "Path to weights .pt file (required). Three trained pipelines "
            "to choose from: runs/spinexr_yolo11s_p2/weights/best.pt, "
            "runs/spinexr_rt_detr_l/weights/best.pt, "
            "runs/spinexr_sparse_rcnn/weights/best.pt."
        ),
    ),
    data: Path = typer.Option(CONFIGS_DIR / "data.yaml", help="Dataset YAML."),
    split: str = typer.Option("val", help="Split: val or test."),
    conf: float = typer.Option(
        0.001,
        help=(
            "Confidence threshold. Default 0.001 follows the VinDr-SpineXR MICCAI "
            "2021 protocol for fair mAP; issue #8 suggested 0.25 — pass --conf 0.25 "
            "for a deployment-threshold snapshot."
        ),
    ),
    iou: float = typer.Option(
        0.6,
        help=(
            "NMS IoU threshold. Default 0.6 follows the ultralytics val protocol; "
            "issue #8 suggested 0.45 (predict default) — pass --iou 0.45 for that."
        ),
    ),
    augment: bool = typer.Option(True, help="Test-time augmentation."),
    visualize: bool = typer.Option(True, help="Save N sample images with GT vs pred overlays."),
    n_vis: int = typer.Option(10, help="Number of sample images to visualise."),
    out: Path | None = typer.Option(
        None,
        help=(
            "Override JSON output path. Default: "
            "results/eval_<run_id>_<split>.json (relative to project root)."
        ),
    ),
    results_dir: Path = typer.Option(
        PROJECT_ROOT / "results", help="Directory for per-run JSON output."
    ),
) -> None:
    """Evaluate a SpineXR YOLO checkpoint and dump full metrics."""
    if not weights.exists():
        typer.echo(f"✗ Weights not found: {weights}")
        raise typer.Exit(1)

    run_id = _run_id_from_weights(weights)
    out_path = out or (results_dir / f"eval_{run_id}_{split}.json")
    vis_dir = (out_path.parent / f"eval_{run_id}_{split}_samples") if visualize else None

    metrics = evaluate_model(
        weights_path=weights,
        data_yaml=str(data),
        split=split,
        conf=conf,
        iou=iou,
        augment=augment,
    )
    metrics["run_id"] = run_id

    if visualize and vis_dir is not None:
        typer.echo(f"\n🖼  Saving {n_vis} sample visualisations to {vis_dir}/ ...")
        saved = visualize_predictions(
            weights_path=weights,
            data_yaml=str(data),
            split=split,
            output_dir=vis_dir,
            n_samples=n_vis,
        )
        metrics["sample_images"] = [str(p) for p in saved]
        typer.echo(f"   ✓ wrote {len(saved)} images")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2))
    typer.echo(f"\n✓ Metrics written to {out_path}")


if __name__ == "__main__":
    app()
