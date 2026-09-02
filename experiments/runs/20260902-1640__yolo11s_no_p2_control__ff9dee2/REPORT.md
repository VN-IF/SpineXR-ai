# yolo11s_no_p2_control — `20260902-1640__yolo11s_no_p2_control__ff9dee2`

**Status:** done · **Protocol:** v1 · **Seed:** 42 · **Duration:** 10890s

## 1. The experiment

With a single-parent config chain, this file is the whole diff against its parent.

```yaml
# CONTROL — YOLO11s WITHOUT the P2 head. The other half of E001.
#
# E001's hypothesis is "a stride-4 P2 head raises AP50 on Osteophytes". Nothing
# in the suite could test it. E002 is RT-DETR-l and E003 is YOLO26s+P2, so both
# change the architecture wholesale; comparing E001 against either measures
# "yolo11s+P2 vs a different model", never "P2 vs no P2". E001 finished at
# mAP@0.5 = 0.2383 with Osteophytes at AP50 0.364 and 1009 small boxes still
# missed, and that number cannot be attributed to P2 without this run.
#
# The ablation is exact by construction: this file extends E001's OWN parent
# and overrides a single key. Under single-parent inheritance the diff below
# IS the diff between the two runs -- epochs, patience, freeze, optimiser, lr,
# loss weights and augmentation are inherited, not retyped, so they cannot
# drift apart later.
#
# Measured before writing this, not assumed (both built on CPU from their specs):
#
#   arch                        layers   backbone[0:10] module types   init transfer
#   configs/archs/yolo11s-p2      30     Conv Conv C3k2 ... SPPF        297/593
#   yolo11s.yaml (stock)          24     Conv Conv C3k2 ... SPPF        499/499
#
# So `freeze: 10` freezes identical module types in both -- the inherited value
# means the same thing here, which is the one inherited setting that could
# silently have meant something else.
#
# The confound that CANNOT be removed, and must be reported with any delta:
#   P2 starts with 296 randomly initialised tensors, because the P2 head and
#   the wider neck have no counterpart in COCO-pretrained yolo11s. This control
#   starts fully pretrained. Part of any gap is "more pretrained weights", not
#   "finer stride". That is inherent to adding a head COCO never had; naming it
#   is the honest option, hiding it is not.

extends: models/yolo11s_p2.yaml

meta:
    name: yolo11s_no_p2_control
    hypothesis: >
        Removing the P2 head lowers AP50 on Osteophytes and leaves the six
        rare classes roughly unchanged. Osteophytes is 33% small by COCO area
        and 82% of all boxes; the rare classes are 4.1% small combined, with
        Vertebral collapse and Spondylolysthesis at literally 0%. A stride-4
        head can only act on boxes that were small to begin with.

        Falsification, and the reason this run exists: if AP50 on Osteophytes
        is NOT lower here, then E001's headline owes nothing to P2, and the
        four extra layers and their 296 random tensors were paid for with no
        return. Read the per-class column, never the global mean -- 82% of the
        boxes can move that on their own in either direction.

        Confound to report alongside any delta: this control transfers 499/499
        COCO tensors while E001 transfers 297/593.

model:
    arch: yolo11s.yaml # stock P3/8 + P4/16 + P5/32. The single key that differs.
```

## 2. Provenance

| | |
|---|---|
| Commit | `ff9dee2` |
| Split hashes | test=`aa6c75ff`, train=`40bd463e`, val=`60e8a3b0` |
| Preprocessing | `—`  |
| Hardware | Tesla T4 |
| Versions | cuda=13.0, numpy=1.26.4, pycocotools=2.0.11, python=3.11.12, torch=2.13.0, ultralytics=8.4.38 |

Both hashes matter. The split files list paths, so they stay byte-identical when
preprocessing changes underneath them.

## 3. Results

**mAP@0.5 = 0.2760** · mAP@0.5:0.95 = 0.1263 · AP_small = 0.0361 · AP_large = 0.1384

| Class | GT | AP@50 | AP@75 | P | R | missed S/M/L |
|---|---:|---:|---:|---:|---:|---|
| Osteophytes | 2503 | 0.3632 | 0.0446 | 0.502 | 0.359 | 919/683/1 |
| Disc space narrowing | 178 | 0.2160 | 0.0389 | 0.251 | 0.247 | 5/110/18 |
| Surgical implant | 115 | 0.5547 | 0.3717 | 0.446 | 0.574 | 26/16/5 |
| Other lesions | 113 | 0.0180 | 0.0045 | 0.143 | 0.018 | 10/56/32 |
| Foraminal stenosis | 67 | 0.1512 | 0.0386 | 0.333 | 0.134 | 10/45/3 |
| Vertebral collapse | 64 | 0.4219 | 0.1311 | 0.532 | 0.391 | 0/20/17 |
| Spondylolysthesis | 56 | 0.2068 | 0.0477 | 0.583 | 0.125 | 0/16/24 |

Every number here comes from `evaluate.py` via pycocotools. The `val_map50` in
`train_metrics.jsonl` is the framework's own and is for convergence only.

## 4. Confusion

| actual \ predicted | Osteophytes | Disc space narrowing | Foraminal stenosis | Other lesions | Spondylolysthesis | Surgical implant | Vertebral collapse | background |
|---|---|---|---|---|---|---|---|---|
| **Osteophytes** | 898 | 2 | 0 | 0 | 0 | 0 | 0 | 1603 |
| **Disc space narrowing** | 0 | 44 | 0 | 0 | 1 | 0 | 0 | 133 |
| **Foraminal stenosis** | 0 | 0 | 9 | 0 | 0 | 0 | 0 | 58 |
| **Other lesions** | 7 | 3 | 0 | 2 | 0 | 3 | 0 | 98 |
| **Spondylolysthesis** | 0 | 9 | 0 | 0 | 7 | 0 | 0 | 40 |
| **Surgical implant** | 0 | 0 | 0 | 0 | 0 | 66 | 2 | 47 |
| **Vertebral collapse** | 0 | 0 | 0 | 1 | 0 | 1 | 25 | 37 |
| **background** | 883 | 117 | 18 | 11 | 4 | 78 | 20 | 0 |

Rows are ground truth, columns are predictions, at conf=0.25. Reading a row answers the question that matters: of this class's boxes, where did they go. The last column is ground truth that was never detected at all.

## 5. Convergence

Best epoch **38** of 64, by `val_map50_95`. This is the metric the framework ranks checkpoints by, so these are the weights the figures above were computed from.
See `plots/` for the curve, and `train_metrics.jsonl` for the numbers.

## 6. Critique

- ⚠️ **WARN C2** — Class collapse — most ground truth for these classes was never detected at all: Osteophytes (1603/2503 to background); Disc space narrowing (133/178 to background); Foraminal stenosis (58/67 to background); Other lesions (98/113 to background); Spondylolysthesis (40/56 to background); Vertebral collapse (37/64 to background). Global mAP can look healthy while this is happening, because one head class can carry it.

## 7. Notes

Human commentary lives in `NOTES.md`, which this report never touches.
