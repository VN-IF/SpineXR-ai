# yolo11s_p2_baseline — `20260901-1825__yolo11s_p2_baseline__0281671`

**Status:** done · **Protocol:** v1 · **Seed:** 42 · **Duration:** 19903s

## 1. The experiment

With a single-parent config chain, this file is the whole diff against its parent.

```yaml
# CHALLENGER 1 — YOLO11s + P2 head, default settings.
#
# This is the reference run for the P2 family: every later E0xx variant
# reports its delta against this one.

extends: models/yolo11s_p2.yaml

meta:
    name: yolo11s_p2_baseline
    hypothesis: >
        A stride-4 P2 head raises AP50 on OSTEOPHYTES, and leaves the rare
        classes roughly unchanged. Measured on our own labels: Osteophytes is
        33% "small" by COCO area (median 1,549 px2) and is 82% of all boxes,
        while the six rare classes are only 4.1% small -- Vertebral collapse
        and Spondylolysthesis have literally 0% small and are 89% and 79%
        LARGE. A finer stride cannot help boxes that were never small.

        This corrects an earlier version of this hypothesis, which claimed P2
        would help "the small rare classes (Foraminal stenosis, Osteophytes)".
        That conflated small with rare, and in this dataset the two are close
        to opposites. Foraminal stenosis is 85% medium; Osteophytes is not rare.

        Falsification: if mAP@0.5 rises, check the per-class table before
        celebrating. A gain concentrated in Osteophytes is the predicted
        result, not evidence that the rare-class problem is solved -- 82% of
        the boxes can move the global mean on their own.
```

## 2. Provenance

| | |
|---|---|
| Commit | `0281671` |
| Split hashes | test=`aa6c75ff`, train=`40bd463e`, val=`60e8a3b0` |
| Preprocessing | `—`  |
| Hardware | Tesla T4 |
| Versions | cuda=13.0, numpy=1.26.4, pycocotools=2.0.11, python=3.11.12, torch=2.13.0, ultralytics=8.4.38 |

Both hashes matter. The split files list paths, so they stay byte-identical when
preprocessing changes underneath them.

## 3. Results

**mAP@0.5 = 0.2383** · mAP@0.5:0.95 = 0.0955 · AP_small = 0.0482 · AP_large = 0.0939

| Class | GT | AP@50 | AP@75 | P | R | missed S/M/L |
|---|---:|---:|---:|---:|---:|---|
| Osteophytes | 2503 | 0.3636 | 0.0404 | 0.499 | 0.338 | 1009/648/1 |
| Disc space narrowing | 178 | 0.2048 | 0.0356 | 0.287 | 0.174 | 5/119/22 |
| Surgical implant | 115 | 0.3348 | 0.1523 | 0.198 | 0.574 | 28/15/5 |
| Other lesions | 113 | 0.0097 | 0.0011 | 0.000 | 0.000 | 10/58/32 |
| Foraminal stenosis | 67 | 0.1635 | 0.0171 | 0.280 | 0.104 | 10/47/3 |
| Vertebral collapse | 64 | 0.3586 | 0.0853 | 0.442 | 0.297 | 0/21/19 |
| Spondylolysthesis | 56 | 0.2331 | 0.0503 | 0.344 | 0.196 | 0/19/24 |

Every number here comes from `evaluate.py` via pycocotools. The `val_map50` in
`train_metrics.jsonl` is the framework's own and is for convergence only.

## 4. Confusion

| actual \ predicted | Osteophytes | Disc space narrowing | Foraminal stenosis | Other lesions | Spondylolysthesis | Surgical implant | Vertebral collapse | background |
|---|---|---|---|---|---|---|---|---|
| **Osteophytes** | 845 | 0 | 0 | 0 | 0 | 0 | 0 | 1658 |
| **Disc space narrowing** | 0 | 31 | 0 | 0 | 1 | 0 | 0 | 146 |
| **Foraminal stenosis** | 0 | 0 | 7 | 0 | 0 | 0 | 0 | 60 |
| **Other lesions** | 8 | 2 | 0 | 0 | 0 | 3 | 0 | 100 |
| **Spondylolysthesis** | 0 | 2 | 0 | 0 | 11 | 0 | 0 | 43 |
| **Surgical implant** | 0 | 0 | 0 | 0 | 0 | 66 | 1 | 48 |
| **Vertebral collapse** | 0 | 0 | 0 | 0 | 0 | 5 | 19 | 40 |
| **background** | 841 | 73 | 18 | 6 | 20 | 260 | 23 | 0 |

Rows are ground truth, columns are predictions, at conf=0.25. Reading a row answers the question that matters: of this class's boxes, where did they go. The last column is ground truth that was never detected at all.

## 5. Convergence

Best epoch **100** of 101, by `val_map50`. This run predates `val_map50_95`, which is what the framework actually ranks checkpoints by, so this is **not** necessarily the epoch that produced the evaluated weights.
See `plots/` for the curve, and `train_metrics.jsonl` for the numbers.

## 6. Critique

- ⚠️ **WARN C2** — Class collapse — most ground truth for these classes was never detected at all: Osteophytes (1658/2503 to background); Disc space narrowing (146/178 to background); Foraminal stenosis (60/67 to background); Other lesions (100/113 to background); Spondylolysthesis (43/56 to background); Vertebral collapse (40/64 to background). Global mAP can look healthy while this is happening, because one head class can carry it.
- ⚠️ **WARN C4** — Best epoch is the last one (100). The run had not converged; a longer schedule would probably still be improving. Judged by `val_map50`: this run has no `val_map50_95`, which is what the framework ranks checkpoints by, so the evaluated weights may come from a much earlier epoch.

## 7. Notes

Human commentary lives in `NOTES.md`, which this report never touches.
