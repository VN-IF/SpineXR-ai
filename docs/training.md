# Training — SpineXR YOLOv8 Baseline

This document covers the full training pipeline for **AI-06**: configuration, running training, experiment tracking, checkpoints, resume, and reading outputs.

---

## Architecture overview

```
scripts/train.py          ← CLI entry point (typer)
    └── spinexr.training.train
            ├── _init_wandb()                 ← initialise W&B run before training
            ├── _make_metrics_log_callback()  ← write JSONL metrics each epoch
            ├── _make_last_pt_callback()      ← upload last.pt as W&B artifact
            ├── train_model()                 ← full training from config YAML
            └── train_prototype()             ← quick YOLOv8n run (50 epochs)
                    └── ultralytics YOLO.train()
```

**Execution flow of `train_model()`:**

1. Read `configs/train.yaml` → load hyperparameters
2. `_init_wandb()` — initialise W&B run with the full config before ultralytics starts
3. Initialise the YOLO model (base weights, or checkpoint file when resuming)
4. Register two callbacks on the `on_fit_epoch_end` event:
   - `_make_metrics_log_callback` → append one line to `train_metrics.jsonl`
   - `_make_last_pt_callback` → upload `last.pt` as a W&B artifact on the final epoch
5. `model.train()` runs — ultralytics' built-in W&B callback logs metrics and loss curves, saves `best.pt` and `last.pt`, then calls `wandb.finish()`

---

## Installation

```bash
# Core + training dependencies
pip install -e ".[training]"

# Log in to W&B (once per machine)
wandb login
```

---

## Config reference (`configs/train.yaml`)

| Field | Description | Default |
|---|---|---|
| `model` | Starting weights (yolov8n/s/m/l.pt) | `yolov8m.pt` |
| `data` | Path to the dataset YAML | `configs/data.yaml` |
| `epochs` | Maximum number of epochs | `150` |
| `patience` | Early-stopping patience (epochs) | `30` |
| `batch` | Batch size | `16` |
| `imgsz` | Input image size (px) | `1024` |
| `lr0` | Initial learning rate | `0.001` |
| `seed` | Random seed for reproducibility | `42` |
| `amp` | Mixed-precision training (required on Modal GPU) | `true` |
| `project` | Local directory for run outputs | `runs` |
| `name` | Run name (subdirectory inside `project`) | `spinexr_yolo11s` |
| `wandb_project` | W&B project name | `spinexr` |
| `wandb_entity` | W&B team slug (empty = personal account) | `""` |

**Augmentation tuned for spinal X-rays:**

- `hsv_h: 0.0`, `hsv_s: 0.0` — no colour jitter (grayscale images)
- `flipud: 0.0` — no vertical flip (spine has anatomical orientation)
- `fliplr: 0.5` — horizontal flip is safe
- `mosaic: 0.3`, `mixup: 0.1` — light augmentation; `close_mosaic: 30` disables mosaic in the last 30 epochs so early-stopping (`patience: 25`) can only trigger inside the clean-distribution phase
- `erasing: 0.0` — random erasing OFF (could wipe the lesion itself on rare-class samples)
- `copy_paste`, `dropout` — removed: both are no-ops on detection labels in ultralytics ≥ 8.4 (copy_paste needs polygon masks; dropout only attaches to the classification head)
- `cls: 1.5` — 3× default; biases optimisation toward classification, but does NOT directly rebalance the 46× class imbalance (cls is a global multiplier, not a per-class weight). Real rare-class rescue still requires dataloader-level oversampling.

---

## Running training

### Full training (from `configs/train.yaml`)

```bash
python scripts/train.py
# or
make train
```

### Quick prototype (YOLOv8n, 50 epochs, batch=8)

```bash
python scripts/train.py --prototype
```

Use this to validate the end-to-end pipeline before launching a full run.

### Custom config

```bash
python scripts/train.py --config configs/train_small.yaml
```

---

## Resuming an interrupted run

### Auto-detect checkpoint (looks for `runs/<name>/weights/last.pt`)

```bash
python scripts/train.py --resume
```

### Explicit checkpoint path

```bash
python scripts/train.py --resume --weights runs/spinexr_yolo11s/weights/last.pt
```

> **Technical note:** ultralytics requires the checkpoint to be loaded directly as the model (`YOLO("last.pt")`). Passing `resume=True` alongside base weights is silently ignored by the library. The script handles this automatically.

If the checkpoint does not exist, a `FileNotFoundError` with an actionable message is raised — training will never silently restart from scratch.

---

## Experiment tracking (W&B)

After `wandb login`, every `train_model()` call automatically logs:

| What | How |
|---|---|
| Full hyperparameter config | `wandb.init(config=...)` in `_init_wandb()` |
| Per-epoch loss curves (box, cls, dfl) | ultralytics built-in W&B callback |
| mAP@0.5 and mAP@0.5:0.95 per epoch | ultralytics built-in W&B callback |
| `best.pt` (W&B artifact) | ultralytics `on_train_end` callback |
| `last.pt` (W&B artifact) | `_make_last_pt_callback` on the final epoch |

W&B project: **`spinexr`** — configured via `wandb_project` in `train.yaml`.

If `wandb` is not installed, training runs normally and tracking is skipped silently.

---

## Output structure

```
runs/
└── spinexr_yolo11s/
    ├── weights/
    │   ├── best.pt          ← highest val mAP checkpoint
    │   └── last.pt          ← last epoch checkpoint (used for resume)
    ├── results.csv          ← per-epoch metrics (generated by ultralytics)
    ├── train_metrics.jsonl  ← per-epoch metrics in JSONL format (machine-readable)
    ├── confusion_matrix.png
    ├── PR_curve.png
    └── ...
```

**Checkpoints are never committed to git** — `runs/` and `*.pt` are excluded in `.gitignore`. Long-term storage is handled by W&B artifacts.

### Reading `train_metrics.jsonl`

```python
import json
from pathlib import Path

metrics = [
    json.loads(line)
    for line in Path("runs/spinexr_yolo11s/train_metrics.jsonl").read_text().splitlines()
]
# [{"epoch": 0, "box_loss": 1.23, "cls_loss": 0.45, "dfl_loss": 0.67,
#   "mAP50": 0.12, "mAP50_95": 0.08}, ...]
```

---

## Makefile targets

```bash
make train    # python scripts/train.py
make split    # generate train/val/test splits before training
```

---

## Pre-flight checklist

- [ ] Dataset prepared: `make data` (organize → convert → labels → split → validate)
- [ ] `configs/data.yaml` points to the correct `path` for your data directory
- [ ] `wandb login` completed (or `WANDB_API_KEY` set in environment)
- [ ] GPU available: `device: 0` in `train.yaml`, or change to `device: cpu` for local testing
