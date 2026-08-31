#!/usr/bin/env python3
"""Sanity check: can YOLO11s overfit a single mini-batch on our data?

If a model with full capacity CANNOT drive train loss towards zero on a
tiny fixed subset (no augmentation, no regularisation, high LR), then
something is broken UPSTREAM of training:

- Labels misaligned with images (most common: x/y swap, wrong image dims).
- Class IDs out of range or off-by-one.
- Image preprocessing destroying the signal (e.g. CLAHE artefacts swamping
  lesions, percentile clip wiping bright implants).
- Data YAML pointing at the wrong split.

Standard DS practice: run this BEFORE every multi-hour training. Five
minutes here saves a wasted overnight run.

Pass criterion: cls + box + dfl loss should drop by >70% from epoch 1 to
epoch 30 on the mini-batch. If it plateaus, your data pipeline has a bug.

Note on `nbs`: ultralytics defaults `nbs=64` (nominal batch size) and
auto-computes `accumulate = max(round(nbs / batch), 1)`. With our
sanity setup (batch=16, 1 batch per epoch), the default would mean only
~7 real optimizer steps over 30 epochs — sanity would falsely fail with
0% loss drop. We force `nbs=batch` so accumulate=1 and every batch
triggers an optimizer step.

Usage:
    python scripts/sanity_overfit.py                   # 16 images, 30 epochs
    python scripts/sanity_overfit.py --n-images 8 --epochs 50
"""

import contextlib
import json
import shutil
import tempfile
from pathlib import Path

import typer
import yaml
from ultralytics import YOLO

from spinexr.constants import CONFIGS_DIR, DATA_DIR, EXPERIMENTS_DIR

app = typer.Typer()


def _build_mini_split(n_images: int, work_dir: Path) -> Path:
    """Materialise a tiny YOLO data.yaml that points at N train images.

    Picks the FIRST n_images that have a non-empty label file (so all
    samples carry at least one bbox — no negatives, which would let the
    model trivially predict empty and call that "loss zero").
    """
    train_txt = DATA_DIR / "splits" / "train.txt"
    if not train_txt.exists():
        raise FileNotFoundError(f"{train_txt} not found. Run 'make split' first.")

    image_rels = [ln.strip() for ln in train_txt.read_text().splitlines() if ln.strip()]

    chosen: list[str] = []
    for rel in image_rels:
        label_rel = rel.replace("/images/", "/labels/", 1).rsplit(".", 1)[0] + ".txt"
        label_path = DATA_DIR / label_rel
        if label_path.exists() and label_path.read_text().strip():
            chosen.append(rel)
        if len(chosen) >= n_images:
            break

    if len(chosen) < n_images:
        raise RuntimeError(
            f"Only {len(chosen)} labelled images available — cannot build sanity batch of {n_images}."
        )

    mini_txt = work_dir / "sanity.txt"
    mini_txt.write_text("\n".join(chosen) + "\n")

    base_data = yaml.safe_load((CONFIGS_DIR / "data.yaml").read_text())
    sanity_data = dict(base_data)
    sanity_data["path"] = str(DATA_DIR.resolve())
    sanity_data["train"] = str(mini_txt.resolve())
    sanity_data["val"] = str(mini_txt.resolve())  # val == train: we WANT overfit
    sanity_data.pop("test", None)

    sanity_yaml = work_dir / "sanity_data.yaml"
    sanity_yaml.write_text(yaml.safe_dump(sanity_data, sort_keys=False))
    return sanity_yaml


@app.command()
def main(
    n_images: int = typer.Option(16, help="Mini-batch size for the sanity test."),
    epochs: int = typer.Option(30, help="Epochs to overfit on the mini batch."),
    imgsz: int = typer.Option(1024, help="Image size."),
    model: str = typer.Option("yolo11s.pt", help="Model to test (default = production)."),
    keep: bool = typer.Option(False, help="Keep the run dir after exit."),
) -> None:
    """Try to overfit a tiny batch — fail loudly if loss does not collapse."""
    run_dir = EXPERIMENTS_DIR / "_sanity" / "sanity_overfit"
    if run_dir.exists():
        shutil.rmtree(run_dir)

    work_dir = Path(tempfile.mkdtemp(prefix="spinexr_sanity_"))
    try:
        sanity_yaml = _build_mini_split(n_images, work_dir)
        typer.echo(f"🧪 Sanity overfit: {n_images} images, {epochs} epochs, {model}")
        typer.echo(f"   data: {sanity_yaml}")

        m = YOLO(model)
        m.train(
            data=str(sanity_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=n_images,  # whole "dataset" is one batch
            nbs=n_images,  # disable grad accumulation — see note below
            patience=0,  # never early-stop a sanity check
            optimizer="AdamW",
            lr0=1e-3,  # higher than prod: we WANT to memorise
            warmup_epochs=0,
            cos_lr=False,
            seed=0,
            project=str(EXPERIMENTS_DIR / "_sanity"),
            name="sanity_overfit",
            exist_ok=True,
            amp=True,
            cache="ram",
            workers=0,
            # Kill all augmentation — we want pixel-identical inputs each epoch.
            hsv_h=0.0,
            hsv_s=0.0,
            hsv_v=0.0,
            degrees=0.0,
            translate=0.0,
            scale=0.0,
            shear=0.0,
            perspective=0.0,
            flipud=0.0,
            fliplr=0.0,
            mosaic=0.0,
            mixup=0.0,
            copy_paste=0.0,
            erasing=0.0,
            multi_scale=False,
            plots=False,
            verbose=True,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    results_csv = run_dir / "results.csv"
    if not results_csv.exists():
        typer.echo("✗ No results.csv found — training did not complete.")
        raise typer.Exit(1)

    rows = results_csv.read_text().strip().splitlines()
    header = [h.strip() for h in rows[0].split(",")]

    def _col(name: str) -> int | None:
        for i, h in enumerate(header):
            if name in h:
                return i
        return None

    def _row_losses(row_str: str) -> dict[str, float]:
        cells = [c.strip() for c in row_str.split(",")]
        out: dict[str, float] = {}
        for k in ("train/box_loss", "train/cls_loss", "train/dfl_loss"):
            idx = _col(k)
            if idx is not None:
                with contextlib.suppress(ValueError):
                    out[k] = float(cells[idx])
        return out

    first = _row_losses(rows[1]) if len(rows) > 1 else {}
    last = _row_losses(rows[-1])

    typer.echo("\n=== Loss collapse check ===")
    failed: list[str] = []
    for k in ("train/box_loss", "train/cls_loss", "train/dfl_loss"):
        if k not in first or k not in last or first[k] <= 0:
            typer.echo(f"  {k}: missing — cannot judge")
            continue
        drop = 1.0 - last[k] / first[k]
        verdict = "OK ✓" if drop > 0.7 else "FAIL ✗"
        typer.echo(f"  {k}: {first[k]:.4f} → {last[k]:.4f}  ({drop * 100:.1f}% drop)  {verdict}")
        if drop <= 0.7:
            failed.append(k)

    summary = {
        "n_images": n_images,
        "epochs": epochs,
        "first_epoch_losses": first,
        "last_epoch_losses": last,
        "failed_components": failed,
    }
    (run_dir / "sanity_summary.json").write_text(json.dumps(summary, indent=2))

    if not keep:
        # Keep summary but drop weights to save disk after a passing run.
        weights = run_dir / "weights"
        if weights.exists() and not failed:
            shutil.rmtree(weights, ignore_errors=True)

    if failed:
        typer.echo(
            "\n✗ Sanity FAILED on " + ", ".join(failed) + ". "
            "Check labels, image preprocessing, and data.yaml before launching production training."
        )
        raise typer.Exit(2)
    typer.echo("\n✓ Sanity passed — model can overfit the mini batch. Pipeline is wired correctly.")


if __name__ == "__main__":
    app()
