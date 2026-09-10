# Leaderboard

Derived from `experiments/runs/*/manifest.json`. Regenerate with `make leaderboard`; never edit by hand.

Every figure here comes from `evaluate.py` via pycocotools. The `val_map50` in `train_metrics.jsonl` is the framework's own number and is not comparable across frameworks.

## Protocol version 1

| Experiment | Seeds | mAP@0.5 | Δ vs best | Notes |
|---|---:|---|---:|---|
| yolo11s_no_p2_control | 2 | 0.279 ± 0.005 | +0.00 pp |  |
| yolo11s_p2_baseline | 1 | 0.238 | -4.11 pp |  |

---

**Sparse R-CNN (ResNet-50) — mAP@0.5 = 33.15%** (Cao et al., MICCAI 2021). _Published figure, not reproduced here._ It becomes a real row once the mmdet adapter can run it on this split, under this protocol.
