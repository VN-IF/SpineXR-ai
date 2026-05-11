# Training — SpineXR three-pipeline benchmark

This document covers training for the three pipelines benchmarked on VinDr-SpineXR. Each pipeline is identified by its own config under `configs/train_*.yaml`; runs are launched through pipeline-specific make targets so every `runs/<name>/` directory is unambiguously attributable to one pipeline + one git commit.

---

## 1. The three pipelines

| Pipeline | Role | Architecture | Config | Make target |
|---|---|---|---|---|
| **Sparse R-CNN** | Baseline (MICCAI 2021, 33.15% mAP@0.5) | ResNet-50 FPN + learned proposals (300) × 6 iterative stages | `configs/train_sparse_rcnn.yaml` | `make train-baseline` |
| **YOLO11s + P2** | Challenger — small-object specialist | YOLO11s backbone + 4-level head (P2/4–P5/32) | `configs/train_yolo11s_p2.yaml` | `make train-yolo11s-p2` |
| **RT-DETR-l** | Challenger — transformer | HGNetv2 + AIFI + Transformer decoder (300 queries) | `configs/train_rt_detr.yaml` | `make train-rt-detr` |

**Comparison protocol:**

- **Identical train/val split** — seed=42 hardcoded in `src/spinexr/constants.py` (`RANDOM_SEED`), study-level stratified via `MultilabelStratifiedShuffleSplit`. All three pipelines see the same 8,371 train / 2,095 val images.
- **Identical val metrics** — `conf=0.001`, `iou=0.6`, `augment=True` (Ultralytics val defaults; matches the MICCAI 2021 baseline protocol).
- **Reporting** — every challenger reports Δ-mAP@0.5 vs the Sparse R-CNN baseline, plus per-class Δ-AP50 (the only way to spot rare-class collapse hidden by a 47× imbalance).

---

## 2. Architecture overview

```
scripts/train.py                          ← CLI entry (typer, --config required)
    └── spinexr.training.train
            ├── _select_model_class()     ← dispatches RTDETR vs YOLO by name prefix
            ├── _init_wandb()             ← W&B run with full config
            ├── _make_metrics_log_callback() ← per-epoch JSONL (loss + per-class AP)
            ├── _make_last_pt_callback()  ← upload last.pt as W&B artifact
            ├── train_model()             ← from a pipeline YAML
            └── train_prototype()         ← 500-image toolchain smoke (NOT a benchmark)
                    └── ultralytics YOLO.train() or RTDETR.train()
```

**Execution flow of `train_model(config_path)`:**

1. Load the pipeline YAML; set `RANDOM_SEED` for any data-side RNG.
2. `_init_wandb()` — start the W&B run with the full config (before ultralytics).
3. `_select_model_class(model_name)` returns `RTDETR` if the model name starts with `rtdetr`, else `YOLO`.
4. Instantiate the model (base weights, or checkpoint when resuming).
5. Register two `on_fit_epoch_end` callbacks:
   - `_make_metrics_log_callback` → append one line per epoch to `train_metrics.jsonl` (includes per-class AP50, the only signal that catches rare-class collapse).
   - `_make_last_pt_callback` → upload `last.pt` as a W&B artifact on the final epoch.
6. `model.train()` runs.

---

## 3. Running training

### Pick one pipeline (no default — by design)

```bash
make train-list                 # show the three pipelines and their roles
make train-yolo11s-p2           # YOLO11s + P2 head challenger
make train-rt-detr              # RT-DETR-l challenger
make train-baseline             # Sparse R-CNN baseline (needs MMDetection)
```

`scripts/train.py` does NOT have a default config. This is intentional: every run on disk has to come from a deliberate pipeline choice, not an "I forgot which one I ran" accident. The make target prints a banner with the config path, output dir, git commit short SHA, and timestamp before training starts — that banner is the audit trail.

### Toolchain smoke (500-image subset, ~5 min, no science)

```bash
python scripts/train.py --prototype --config configs/train_yolo11s_p2.yaml
```

This is NOT a benchmark pipeline. Its purpose is to verify the Ultralytics + dataset + W&B + callback wiring works end-to-end on a short schedule. For the correctness signal before a multi-hour run use `make sanity` (overfit-1-batch).

### Resume an interrupted run

```bash
# Auto-detect runs/<name>/weights/last.pt
python scripts/train.py --config configs/train_yolo11s_p2.yaml --resume

# Explicit checkpoint
python scripts/train.py --config configs/train_rt_detr.yaml --resume \
    --weights runs/spinexr_rt_detr_l/weights/last.pt
```

Ultralytics requires the checkpoint to be loaded directly as the model (`YOLO("last.pt")` or `RTDETR("last.pt")`); the script handles this. If the checkpoint does not exist, a `FileNotFoundError` with an actionable message is raised — training will never silently restart from scratch.

---

## 4. Sparse R-CNN baseline — current status

`configs/train_sparse_rcnn.yaml` is a **specification**, not yet a runnable. The current training entry (`scripts/train.py` → `src/spinexr/training/train.py:_select_model_class`) only dispatches Ultralytics YOLO and RTDETR. Bringing Sparse R-CNN online needs:

1. `pip install mmdet>=3.3.0` (and matching mmcv).
2. A `scripts/yolo2coco.py` converter that reads `data/splits/{train,val}.txt` and emits COCO JSON pointing at the same JPGs (no pixel copy).
3. A third branch in `_select_model_class` (or a dedicated mmdet path in `train_model`) that dispatches when `framework: mmdet` is set in the YAML, and calls `mmdet.apis.train_detector`.

Until then, `make train-baseline` fails with a clear message pointing at the config header. The two challenger pipelines are independent of that work — they can be trained and evaluated immediately.

---

## 5. Experiment tracking (W&B)

After `wandb login`, every `train_model()` call automatically logs:

| What | How |
|---|---|
| Full hyperparameter config (the pipeline YAML) | `wandb.init(config=...)` in `_init_wandb()` |
| Per-epoch loss curves | ultralytics built-in W&B callback (loss names differ per framework: YOLO `box/cls/dfl`, RT-DETR `giou/cls/l1`) |
| mAP@0.5 and mAP@0.5:0.95 | ultralytics built-in W&B callback |
| `best.pt` | ultralytics `on_train_end` callback (artifact) |
| `last.pt` | `_make_last_pt_callback` on the final epoch (artifact) |
| Per-class AP50/AP50:95 each epoch | `_make_metrics_log_callback` → `train_metrics.jsonl` (the *only* signal that catches rare-class collapse — global mAP is dominated by Osteophytes at 47× imbalance) |

W&B project: **`spinexr`** — configured via `wandb_project` inside each pipeline YAML.

If `wandb` is not installed, training runs normally and tracking is skipped silently.

---

## 6. Output structure

```
runs/
├── spinexr_sparse_rcnn/      ← from train_sparse_rcnn.yaml
├── spinexr_yolo11s_p2/       ← from train_yolo11s_p2.yaml
│   ├── weights/
│   │   ├── best.pt           ← highest val mAP checkpoint
│   │   └── last.pt           ← last epoch (used for resume)
│   ├── results.csv           ← per-epoch metrics (ultralytics)
│   ├── train_metrics.jsonl   ← per-epoch metrics + per-class AP (machine-readable)
│   ├── confusion_matrix.png
│   └── PR_curve.png
└── spinexr_rt_detr_l/        ← from train_rt_detr.yaml
```

Run names come from `name:` in each pipeline YAML. Each pipeline has its own dir so cross-pipeline comparison is `runs/spinexr_yolo11s_p2/train_metrics.jsonl` vs `runs/spinexr_rt_detr_l/train_metrics.jsonl` — no file collisions.

**Checkpoints are never committed to git** — `runs/` and `*.pt` are gitignored. Long-term storage is W&B artifacts.

### Reading `train_metrics.jsonl`

```python
import json
from pathlib import Path

metrics = [
    json.loads(line)
    for line in Path("runs/spinexr_yolo11s_p2/train_metrics.jsonl").read_text().splitlines()
]
# [{"epoch": 0, "box_loss": 1.23, "cls_loss": 0.45, "dfl_loss": 0.67,
#   "mAP50": 0.12, "mAP50_95": 0.08,
#   "AP50_Osteophytes": 0.24, "AP5095_Osteophytes": 0.08, ...}, ...]
```

For RT-DETR runs the loss key names are `giou_loss`, `cls_loss`, `l1_loss` (set by the trainer's `loss_names`) — the callback is loss-name-agnostic.

---

## 7. Sanity check before every long run (`make sanity`)

```bash
make sanity
# or
python scripts/sanity_overfit.py --n-images 16 --epochs 30
```

`scripts/sanity_overfit.py` builds a 16-image mini-batch from `data/splits/train.txt` (only images with at least one bbox), turns OFF every augmentation, and trains YOLO11s on it for 30 epochs at a higher LR. Success: **each of box / cls / dfl loss drops by > 70%** between epoch 1 and 30. If they don't, something upstream of training is broken — most often:

- Labels misaligned with images (x/y swap, wrong image dims).
- Class IDs out of range or off-by-one.
- Image preprocessing destroying the signal (e.g. percentile clip wiping a class).
- `data.yaml` pointing at the wrong split.

Exits with code `2` on failure, so it is safe to chain in front of a long run: `make sanity && make train-yolo11s-p2`. Five minutes here saves a wasted overnight run — this was the failure mode of the prior YOLO11x experiment.

---

## 8. Evaluation (`make eval`)

```bash
make eval                                            # val split, auto-pick best.pt
make eval SPLIT=test                                 # official VinDr-SpineXR test (2,077 images)
make eval WEIGHTS=runs/spinexr_yolo11s_p2/weights/best.pt
```

`scripts/evaluate.py` writes `eval_<split>.json` next to the weights with global mAP@0.5 / mAP@0.5:0.95 and per-class AP50 / AP50:0.95 for all 7 lesion classes.

**Default thresholds** (in `src/spinexr/training/evaluate.py`):

| Param | Value | Why |
|---|---|---|
| `conf` | `0.001` | Matches Ultralytics `model.val()` default and the MICCAI 2021 protocol (33.15% baseline). A higher `conf` (e.g. 0.25) under-counts recall and silently makes the model look worse. |
| `iou` | `0.6` | NMS IoU; same protocol. |
| `augment` | `True` | Test-time augmentation. Typically +1-3 mAP for medical detection at the cost of ~3-4× val time. Pass `--no-augment` for fast smoke tests. |

Pair every reported number with the `(split, conf, iou, augment)` tuple printed in the script header — comparing mAPs computed under different protocols is meaningless.

---

## 9. Makefile cheat sheet

```bash
make data                         # full data pipeline (organize → convert → labels → split → validate)
make split                        # just the split step
make sanity                       # overfit-1-batch sanity (run BEFORE every multi-hour training)
make preflight                    # CPU schema/safety tests; GPU smoke tests auto-skip when no GPU

make train-list                   # show the three pipelines
make train-baseline               # Sparse R-CNN — MICCAI 2021 baseline (33.15% mAP@0.5)
make train-yolo11s-p2             # YOLO11s + P2 challenger
make train-rt-detr                # RT-DETR-l challenger

make eval                         # eval on val, auto-pick best.pt
make eval SPLIT=test              # eval on the official test set
```

---

## 10. Pre-flight checklist (before kicking a multi-hour run)

- [ ] Dataset prepared: `make data` (organize → convert → labels → split → validate)
- [ ] `configs/data.yaml` points to the correct `path` for your data directory
- [ ] `wandb login` completed (or `WANDB_API_KEY` set in environment)
- [ ] GPU available: `device: 0` in the pipeline YAML, or change to `device: cpu` for local testing
- [ ] `make preflight` passes (schema/safety tests for both Ultralytics pipelines)
- [ ] `make sanity` passes (loss collapses on a 16-image mini-batch)
- [ ] Pipeline target intentional (`make train-yolo11s-p2` or `make train-rt-detr`) — the banner output confirms it
