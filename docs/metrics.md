# Detection Metrics — Choosing and Interpreting

This document explains the metrics used to evaluate the SpineXR detector, why each one exists, and which to report in which context. It is opinionated: every metric described here drives at least one concrete decision (model selection, threshold tuning, deployment go/no-go, or a clinical sanity check).

> **Where the numbers come from.** Every citable figure is produced by
> `src/spinexr/experiments/evaluate.py` via pycocotools, from a
> `predictions.json` that adapters emit and never score themselves. This
> matters for comparability: each framework computes mAP its own way (101-point
> interpolation vs trapezoid, different IoU matching), so an Ultralytics number
> and an MMDetection number are two different measurements. pycocotools is also
> the ruler the MICCAI 2021 baseline of 33.15% was measured with.
>
> The `val_map50` in `train_metrics.jsonl` is the framework's own number and is
> for convergence diagnosis only — never quote it.
>
> The protocol is two frozen values in `src/spinexr/experiments/__init__.py`:
> `score_threshold=0.001`, `max_det=300`, under `PROTOCOL_VERSION`. TTA is
> deliberately excluded (the three frameworks implement it differently) and so
> is an NMS IoU threshold (meaningless for the DETR family, which uses set
> prediction). See [docs/training.md](training.md) §4.

## Why metric choice is a decision, not a default

The wrong metric makes a bad model look good. Three concrete failure modes:

- A model that **predicts nothing** scores 100% precision (zero false positives) and 0% recall — useless for screening but precision alone hides this.
- A model that **predicts a bbox covering the whole image for every class** can hit very high recall — useless for localization but recall alone hides this.
- A model that performs well on `Osteophytes` (82% of annotations) and poorly on `Vertebral collapse` (1.4%) can have a flattering global mAP — clinically dangerous because the rare class is the severe class.

So metric selection answers a question. The question must come first.

## Building blocks

### IoU — Intersection over Union

How much a predicted bbox overlaps the ground-truth bbox.

```
IoU = area(P ∩ G) / area(P ∪ G)
```

Conventions used in this repo:

- **IoU ≥ 0.5** — the prediction "matches" the ground truth → counted as TP
- **IoU ≥ 0.75** — strict; tests how precise the localization is
- **IoU ∈ {0.5, 0.55, …, 0.95}** — the COCO-style averaging band

For medical detection of small lesions, IoU = 0.5 is already generous (a 3-pixel lesion is unforgiving — being off by 1 pixel can drop IoU below 0.5). We report at multiple thresholds so the localization quality is visible, not hidden.

### TP / FP / FN

Per (class, IoU threshold):

| Term | Meaning |
|------|---------|
| **TP** (True Positive) | Predicted bbox + correct class + IoU ≥ threshold with a real ground-truth bbox |
| **FP** (False Positive) | Predicted bbox that doesn't match any ground truth — a false alarm |
| **FN** (False Negative) | Ground-truth bbox the model failed to predict — a missed lesion |
| TN (True Negative) | Not used for detection — every pixel that's not a lesion is "TN", which would dominate everything |

In medical screening, **FN is much more expensive than FP** (missing a disease beats a false alarm a clinician can dismiss).

### Precision and Recall

```
Precision = TP / (TP + FP)   # of all my predictions, how many were right?
Recall    = TP / (TP + FN)   # of all real lesions, how many did I find?
```

Precision and recall trade off via the confidence threshold:

- High confidence cutoff → fewer predictions → higher precision, lower recall
- Low confidence cutoff → more predictions → lower precision, higher recall

This is why a single (precision, recall) point is not enough — we need the whole curve.

## Single-threshold metrics

These are computed at one specific confidence threshold (often 0.5 or 0.25). They are quick to read but obscure the precision/recall trade-off.

### Precision @ threshold

Useful for: "if a clinician trusts every alert this model raises, what fraction will be correct?"

### Recall @ threshold (Sensitivity)

Useful for: "of every lesion the radiologist would have caught, what fraction does the model find?" In medical literature this is called **sensitivity**.

### F1 score

Harmonic mean of precision and recall:

```
F1 = 2 · P · R / (P + R)
```

Single number that punishes the worse of the two. Useful for picking a deployment threshold once the curve is known.

**Don't use F1 alone for model comparison** — it depends on the chosen threshold, so it can be tuned. Use mAP for selection, F1 for deployment.

## Curve-based metrics

### Precision-Recall curve

Sweep the confidence threshold from high to low. At each value, compute (precision, recall). Plot precision on the y-axis, recall on the x-axis.

A perfect detector has the curve hugging the top-right corner.

### AP — Average Precision

Area under the precision-recall curve for a single class:

```
AP = ∫₀¹ Precision(Recall) dRecall
```

In practice computed by interpolation over a finite set of recall values.

| AP | Reading |
|----|---------|
| 1.0 | Perfect on this class |
| 0.7+ | Strong on a moderately-sized class |
| 0.4-0.7 | Workable; expected range for medical imaging benchmarks |
| <0.4 | Class is broken — investigate before reporting |

### mAP@0.5

Mean AP across all classes, with IoU threshold fixed at 0.5:

```
mAP@0.5 = (1/C) Σᶜ AP_c   evaluated at IoU = 0.5
```

This is the headline number in PASCAL VOC and the YOLOv8 default. It says: "across the seven SpineXR classes, on average, how good is the precision-recall trade-off when the bbox is roughly in the right place?"

### mAP@0.5:0.95 (COCO mAP)

Same averaging across classes, but additionally averaged across ten IoU thresholds:

```
mAP@0.5:0.95 = mean over IoU ∈ {0.50, 0.55, ..., 0.95} of mAP@IoU
```

This is harsher because it requires localizing the bbox more and more tightly. A model can have mAP@0.5 = 0.7 and mAP@0.5:0.95 = 0.4 — meaning it knows where lesions are but doesn't trace them precisely.

For SpineXR we report both; the gap between them is itself a diagnostic.

## Medical-specific reads

### Sensitivity / Specificity (clinician vocabulary)

These are the same numbers under different names — recall = sensitivity = true-positive rate; specificity = true-negative rate. We rename when communicating with the radiology team because that's their vocabulary.

For screening tools, target ranges are usually:

- **Sensitivity ≥ 0.85** so the model is not missing patients
- **Specificity ≥ 0.7** so the radiologist's review queue stays manageable

### FROC — Free-Response ROC

For lesion-detection tasks where the same image can have many lesions, FROC plots **sensitivity vs. average false positives per image**. Standard in chest X-ray and mammography literature; useful when reviewers ask "at 1 FP per image, what's your detection rate?"

We do not currently produce FROC for SpineXR but it's the right metric if/when the team wants to position the model in clinical literature.

### Per-class AP — non-negotiable

Always report AP per class. The seven SpineXR classes vary in size, frequency, and clinical severity:

| Class | Frequency | Clinical severity |
|-------|-----------|-------------------|
| Osteophytes | High (~64% of annotations) | Low |
| Disc space narrowing | Mid | Low–mid |
| Foraminal stenosis | Low | Mid |
| Other lesions | Low | Mid |
| Spondylolysthesis | Low | Mid |
| Surgical implant | Low | Mid (but easy — large bbox) |
| Vertebral collapse | Lowest (~1.4%) | **High** |

A flat global mAP can disguise a model that is excellent on Osteophytes and useless on Vertebral collapse — exactly the inverted ranking from a clinical standpoint.

## Decision matrix: which metric for which audience

| Question | Metric | Why |
|----------|--------|-----|
| Which checkpoint to keep during training? | mAP@0.5 on val | Single number, threshold-free, well behaved as a training signal |
| Is one model architecture better than another? | mAP@0.5:0.95 on val | Penalizes loose bboxes; harder to game |
| Are we ready to ship to clinical review? | Per-class AP @ 0.5 + sensitivity at fixed FP rate | Reveals which classes are weak; sensitivity is the clinician's language |
| What confidence threshold to deploy? | F1 curve @ 0.5 IoU | Pick the threshold that maximizes F1 on val |
| Final paper/report number | mAP@0.5 + mAP@0.5:0.95 on test, **plus per-class breakdown** | Field-standard pair, shown together so neither hides the other |
| Did the new dataset version regress? | Δ(per-class AP) on a frozen val | Single-class regressions are invisible in global mAP |

Use the right one for the right question. Reporting only mAP@0.5 in a clinical context is a tell that the work has not been thought through.

## SpineXR reporting standard

For every training run we record on the val set:

1. mAP@0.5 (headline)
2. mAP@0.5:0.95 (rigor check)
3. Per-class AP@0.5 (the seven rows from the YOLO `val` output)
4. Precision and recall at the model's default confidence (0.001 in `model.val()`)

For the **final** model we run once on test (images listed in `data/splits/test.txt`, with labels resolved from `data/interim/labels/test/`):

5. Same five numbers above
6. A confusion-style breakdown: which classes get confused with which
7. Qualitative review by a clinician on a stratified sample of 50 predictions

The test set is not consulted before step 5. If we tune anything against test mAP, the headline number stops being unbiased and the report cannot be trusted.

## Pitfalls and gotchas

### Reporting only mAP@0.5

Hides localization sloppiness. Always pair with @0.5:0.95.

### Averaging mAP across very different class frequencies

mAP is a *macro* average — every class contributes equally regardless of count. That's the right thing for medical screening (rare-but-severe classes deserve a vote) but counter-intuitive: improving a 200-image class can move mAP more than improving a 13,000-image class.

### Confusing mAP@0.5 across runs trained at different `imgsz`

Larger `imgsz` → smaller lesions are easier to localize → mAP@0.5:0.95 inflates without the model actually being smarter. When comparing runs, hold `imgsz` constant.

### Counting "No finding" images as a class

We don't, and you shouldn't. Empty label files are negative samples — they contribute to FP suppression but they don't have an AP. Including them as a synthetic class would inflate mAP with images that are trivial to "predict" (predicting nothing is correct).

### Train/val/test contamination

If `study_id` leaks across splits, val mAP will look ~5–10 points better than reality. Our splitter stratifies at study level for exactly this reason — see [data_pipeline.md](data_pipeline.md) §4.

### Reading mAP without the seed

A run-to-run variance of ±1 mAP point is normal. Differences below ~2 points are not reliable signals; always look at the per-class breakdown to see whether the difference is systematic.

## TL;DR

- **mAP = mean Average Precision** = mean over classes of the area under each class's precision-recall curve
- **For training**: track mAP@0.5 on val
- **For comparison**: mAP@0.5:0.95 on val
- **For shipping**: per-class AP + sensitivity + a clinician sample review
- **For the final report**: both mAP variants + per-class breakdown on test, run once
- **Always** report per-class — it's the only way to catch silently-broken rare classes
