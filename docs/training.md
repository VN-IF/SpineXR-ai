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
            └── train_prototype()             ← quick YOLO11s run (50 epochs)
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
| `model` | Starting weights (yolo11n/s/m/l.pt) | `yolo11s.pt` |
| `data` | Path to the dataset YAML | `configs/data.yaml` |
| `epochs` | Maximum number of epochs | `150` |
| `patience` | Early-stopping patience (epochs) | `35` |
| `batch` | Batch size | `8` |
| `imgsz` | Input image size (px) | `1024` |
| `lr0` | Initial learning rate (AdamW) | `0.0008` |
| `seed` | Random seed for reproducibility | `42` |
| `freeze` | Number of backbone layers frozen at COCO weights | `10` |
| `amp` | Mixed-precision training (required on Modal GPU) | `true` |
| `project` | Local directory for run outputs | `runs` |
| `name` | Run name (subdirectory inside `project`) | `spinexr_yolo11s` |
| `wandb_project` | W&B project name | `spinexr` |
| `wandb_entity` | W&B team slug (empty = personal account) | `""` |

**Why `freeze: 10`:** with `batch=8` and 7 lesion classes, many batches contain zero positives for rare classes (Vertebral collapse, Foraminal stenosis). BatchNorm running stats updated by such batches drift away from the COCO-pretrained values that already encode useful low-level edge filters. Freezing the first 10 layers (backbone + early neck) keeps those BN stats fixed; the detection head still trains on our data.

**Why `patience: 35`:** kept strictly greater than `close_mosaic: 30` so the no-improvement window crossing the mosaic-off boundary always sees at least 5 clean-distribution epochs. The previous `patience: 25` could fire entirely inside the mosaic phase.

**Augmentation tuned for spinal X-rays:**

- `hsv_h: 0.0`, `hsv_s: 0.0` — no colour jitter (grayscale images)
- `flipud: 0.0` — no vertical flip (spine has anatomical orientation)
- `fliplr: 0.5` — horizontal flip is safe
- `mosaic: 0.0`, `mixup: 0.1` — mosaic OFF: spine X-rays have a strong vertical anatomical axis (sacrum at bottom, cervical at top), so cutting and re-tiling 4 images destroys the global context that helps localise level-specific lesions like foraminal stenosis at L4-L5 vs L5-S1. `close_mosaic: 30` is kept harmless when mosaic is 0; re-enable mosaic only if a controlled ablation shows it helps rare classes.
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

### Quick prototype (YOLO11s, 50 epochs, batch=8)

```bash
python scripts/train.py --prototype
```

Same model family as production (YOLO11s), so prototype findings transfer to the full run. A nano variant (v8n / 11n) finishes faster but underfits the rare classes, which makes its results misleading as a signal for the full run.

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

## Sanity check before every long run (`make sanity`)

```bash
make sanity
# or
python scripts/sanity_overfit.py --n-images 16 --epochs 30
```

`scripts/sanity_overfit.py` builds a 16-image mini-batch from `data/splits/train.txt` (only images with at least one bbox), turns OFF every augmentation, and trains YOLO11s on it for 30 epochs at a higher LR. The success criterion is that **box / cls / dfl loss each drop by more than 70 %** between epoch 1 and epoch 30. If they don't, something upstream of training is broken — most often:

- Labels misaligned with images (x/y swap, wrong image dims).
- Class IDs out of range or off-by-one.
- Image preprocessing destroying the signal (e.g. percentile clip wiping a class).
- `data.yaml` pointing at the wrong split.

The script exits with code `2` on failure, so it is safe to chain in front of a long run: `make sanity && make train`. Five minutes here saves a wasted overnight run — this was the failure mode of the prior YOLO11x experiment.

---

## Evaluation (`make eval`)

```bash
make eval                 # val split (default)
make eval SPLIT=test      # official VinDr-SpineXR test set (2,077 images)

# or the equivalent CLI
python scripts/evaluate.py --split val
python scripts/evaluate.py --split test --weights runs/spinexr_yolo11s/weights/best.pt
```

`scripts/evaluate.py` writes `eval_<split>.json` next to the weights with:

- `map50`, `map` (mAP@0.5 and mAP@0.5:0.95)
- `per_class_ap50` for all 7 lesion classes

**Default thresholds** (set in `src/spinexr/training/evaluate.py`):

| Param | Value | Why |
|---|---|---|
| `conf` | `0.001` | Matches the Ultralytics `model.val()` default and the protocol used by the VinDr-SpineXR MICCAI 2021 baseline (33.15 % mAP@0.5). A higher `conf` (e.g. 0.25) under-counts recall and silently makes our model look worse than it is. |
| `iou` | `0.6` | NMS IoU; same protocol as above. |
| `augment` | `True` | Test-time augmentation. Typically +1-3 mAP for medical detection at the cost of ~3-4× val time. Pass `--no-augment` for fast smoke tests. |

Pair every reported number with the `(split, conf, iou, augment)` tuple printed in the script header — comparing mAPs computed under different protocols is meaningless.

---

## Makefile targets

```bash
make split     # generate train/val/test splits before training
make sanity    # overfit-1-batch sanity test (run BEFORE every multi-hour training)
make train     # python scripts/train.py
make eval      # evaluate best.pt on val (override SPLIT=test for the official test set)
```

---

## Pre-flight checklist

- [ ] Dataset prepared: `make data` (organize → convert → labels → split → validate)
- [ ] `configs/data.yaml` points to the correct `path` for your data directory
- [ ] `wandb login` completed (or `WANDB_API_KEY` set in environment)
- [ ] GPU available: `device: 0` in `train.yaml`, or change to `device: cpu` for local testing
- [ ] `make sanity` passes (loss collapses on a 16-image mini-batch)
