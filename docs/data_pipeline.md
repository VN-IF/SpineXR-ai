# Data Pipeline — Reasoning, Critiques, and Q&A

This document captures the exploration of the data preprocessing pipeline (`make data`) for SpineXR, organized as questions → explanations → critiques → design decisions.

`make data` = `organize → convert → labels → split → validate`

**Input:** VinDr-SpineXR 37GB (DICOM + CSV annotations). A panel of 3 radiologists (rad1/rad2/rad3) labeled the dataset, but they **split the workload** — every image in the CSVs has exactly **one** rad_id. There is no per-image cross-validation.
**Output:** dataset at `data/processed/` ready for YOLOv8.

---

## 1. `make organize` — Reorganize raw data

### What it does

Moves VinDr data from `data/` (download location) into a 3-tier structure:

```
data/
├── raw/         # Original data, IMMUTABLE (never modified)
├── interim/     # Intermediate data (DICOM → JPG, labels, metadata)
└── processed/   # Final data for training (YOLO format)
```

### Data flow

| From | To |
|------|-----|
| `data/annotations/` | `data/raw/annotations/` |
| `data/train_images/` | `data/raw/train_images/` |
| `data/test_images/` | `data/raw/test_images/` |
| `data/LICENSE.txt`, `SHA256SUMS.txt`, PDF | `data/raw/` |

Also **creates skeleton** (empty directories):
- `data/interim/images/{train,test}/`
- `data/processed/images/{train,val,test}/`
- `data/processed/labels/{train,val,test}/`

### Why `shutil.move` instead of copy?

VinDr = 37GB. Copying would take hours and double the disk usage. `shutil.move` on the same filesystem is an **inode rename** — instant.

### Why idempotent (safe to re-run)?

Checks whether `data/raw/annotations/` already exists. If yes → skip. Important because `make data` gets re-run many times during development.

---

## 2. `make convert` — DICOM → JPG with CLAHE

### What it does

Converts X-rays from the medical DICOM format to standard JPG, applying preprocessing so YOLOv8 can read them and training is easier.

### Data flow

| From | To |
|------|-----|
| `data/raw/train_images/*.dicom` | `data/interim/images/train/*.jpg` |
| `data/raw/test_images/*.dicom` | `data/interim/images/test/*.jpg` |
| (new) | `data/interim/metadata_{train,test}.csv` — `image_id, orig_width, orig_height, new_width, new_height, dicom_path, jpg_path` |
| (new, only if any file fails) | `data/interim/metadata_{train,test}_errors.csv` — `image_id, dicom_path, error` |

### Decisions vs ticket #3 acceptance criteria

| AC item | Implementation | Why |
|---------|---------------|-----|
| Output format = PNG | **JPG quality 95** | 10× smaller (~3GB vs ~25GB) makes training I/O bound, not disk-throughput-bound. Quality loss imperceptible on X-ray. Lossless DICOM stays in `data/raw/` for archival. |
| Pad to 1024×1024 | **Aspect-preserving resize, no pad** | YOLOv8 dataloader letterboxes at training time with random pad ratio (better augmentation). Pre-padding wastes ~30% disk on portrait X-rays; if `imgsz` ever changes, pre-pad is wrong. |
| `metadata.json` in `processed/` | **`metadata_*.csv` in `interim/`** | 3-tier raw/interim/processed convention. CSV is friendlier for pandas + spreadsheet review. JSON would be re-derived if a downstream stage needs it. |
| Mapping `dicom_path → png_path` | **`dicom_path` and `jpg_path` columns in metadata CSV** | Same data, denormalized into the same row that holds image dimensions, so downstream code only opens one file. |
| Log file errors, don't crash | **Per-row try/except + `metadata_*_errors.csv`** | Prints first 10 errors to stdout but persists every failure to a CSV (image_id, path, message) so audits and triage can see all of them. |

### Processing steps

1. **VOI LUT** (Value Of Interest Look-Up Table) — applies windowing chosen by the radiologist. Skipping it makes images too dark or too bright.
2. **MONOCHROME1 inversion** — some DICOMs encode "black = high value"; invert them to match MONOCHROME2 convention.
3. **Normalize to uint8 [0, 255]** — DICOM may be 12-bit or 16-bit; JPG needs 8-bit.
4. **CLAHE** (Contrast Limited Adaptive Histogram Equalization) — boosts local contrast so small lesions become visible without saturating bright regions.
5. **Aspect-preserving resize** to `target_size` (letterbox).

### Why save original dimensions to metadata?

**Critical for the next `labels` step.** VinDr annotations use pixel coordinates of the original DICOM. Once we resize to JPG, pixel coordinates no longer match. YOLO uses **normalized coords [0,1]**, so we normalize using the original dimension — the result stays valid regardless of resize.

### Why `opencv-python-headless` instead of `opencv-python`?

Headless skips GUI libraries → smaller Docker images, and the API server doesn't need a GUI.

---

## 3. `make labels` — VinDr annotations → YOLO labels

### What it does

Converts the annotation CSVs (pixel coords) into YOLO label files (one `.txt` per image, normalized coords).

### Data flow

| From | To |
|------|-----|
| `data/raw/annotations/train.csv` | `data/interim/annotations_normalized_train.csv` |
| `data/interim/metadata_train.csv` | (used for normalization) |
| (new) | `data/interim/labels/train/{image_id}.txt` |

Each `.txt` has the format:
```
class_id x_center y_center width height
```
(all normalized to [0,1])

### Class taxonomy

The 7 classes plus their Vietnamese labels live in [`configs/classes.yaml`](../configs/classes.yaml) (single source of truth). See [docs/classes.md](classes.md) for the full table, the reconciliation against the AI-04 ticket spec (which listed different classes than what VinDr-SpineXR actually ships), and the drift-detection tests that catch out-of-sync edits.

### Invalid bbox handling

`vindr_to_yolo` returns `(line, error)`. Per-row outcomes:

- **Valid lesion bbox** → emitted as `class_id cx cy w h`.
- **"No finding" row** → silent skip (no bbox to emit, expected behavior).
- **Invalid bbox** (NaN coords, inverted, unknown class, degenerate after clamp) → skipped AND logged to `data/interim/labels_errors_{split}.csv` with the failure reason. A clean run with no errors deletes any stale errors CSV from a prior run, mirroring the pattern used by the DICOM converter's error log.

### Q: Why normalize and not "consensus"?

Empirical check on the VinDr-SpineXR CSVs:

- Train: 8389/8389 images have exactly one `rad_id`
- Test: 2077/2077 images have exactly one `rad_id`
- No image has both "No finding" rows and lesion rows

So there is no inter-rater agreement to resolve — the 3 radiologists each annotated a disjoint portion of the dataset. `normalize_annotations` therefore does **normalization**, not consensus:

1. Drop the `rad_id` column (unused downstream).
2. Deduplicate identical bbox rows (defensive; should be 0 in practice).
3. Collapse each normal image into one `No finding` row.

### Medical priority note

The **ground truth** is UNION-shaped in the sense that every bbox the rad drew enters the training set. That keeps recall high — the screening priority for this kind of dataset. No filter or threshold removes weak annotations.

### If future data has multiple rads per image

The current code defensively deduplicates bboxes, so a future multi-rater CSV would still produce a valid union. But the module docstring and tests would need to be revisited to decide on a real consensus rule (IoU-based merging, majority vote, etc.). Today's logic is explicitly a no-op for the 1-rad-per-image shape of VinDr-SpineXR v1.0.0.

---

## 4. `make split` — Train/val split, copy test

### What it does

Splits `train_images` into train + val (default 80/20), copies test unchanged into `processed/`.

### Data flow

| From | To |
|------|-----|
| `data/interim/annotations_normalized_train.csv` | (used for splitting) |
| `data/interim/images/train/*.jpg` | `data/processed/images/{train,val}/*.jpg` |
| `data/interim/labels/train/*.txt` | `data/processed/labels/{train,val}/*.txt` |
| `data/interim/images/test/*.jpg` | `data/processed/images/test/*.jpg` (copied as-is) |
| (new) | `data/processed/splits.json` — train/val study mapping |

### Q: Why split by `study_id` instead of `image_id`?

**Prevents data leakage through patient identity.** One `study_id` = one patient, who may have multiple images (AP + lateral views).

If we split by `image_id`:
- Patient A's AP view goes to train, their lateral view goes to val
- The model doesn't "learn" disease signs — it memorizes patient A's anatomy (spine curvature, bone density, machine artifacts...)
- Val accuracy looks artificially high; production fails on new patients

This is a classic pitfall in medical AI.

### Q: How do we ensure balanced disease distribution between train/val?

**Stratified Sampling** via `sklearn.model_selection.StratifiedShuffleSplit`.

**Problem:** A plain random split may accidentally dump all `Vertebral collapse` cases (rare, ~0.5%) into train → val can't measure performance on severe disease.

**Approach:**
1. Each study gets **1 representative label** = most severe disease (using `SEVERITY_RANK`):
   ```
   Vertebral collapse (7) > Surgical implant (6) > Spondylolysthesis (5)
   > Other lesions (4) > Foraminal stenosis (3) > Disc space narrowing (2)
   > Osteophytes (1) > No finding (0)
   ```
2. `StratifiedShuffleSplit` divides so that each class ratio is consistent across train and val

**Why pick the most severe disease?** A study may contain multiple lesions (e.g. `Osteophytes` + `Disc space narrowing`). Stratification needs a single label → choose the most severe because that's the hard, most important class to balance.

### Q: How is the test split labeled?

The VinDr-SpineXR PhysioNet release **publishes test ground truth** in `data/raw/annotations/test.csv` (3,678 lesion bboxes + 1,070 No-finding rows over 2,077 images). It is not a hidden-leaderboard benchmark — anyone with PhysioNet credential access has the labels. The pipeline therefore:

- Runs `prepare_labels.py` for both `train` and `test` (`--split all` is the default)
- Copies test labels into `data/processed/labels/test/` alongside images
- Validates the test split with the same checks as train/val

This means we can compute mAP/precision/recall on test directly. The train/val split (val_fraction = 0.2) is for model selection during development; the held-out test set is for the final reported number.

**Discipline rule:** never look at test predictions before locking the model. If you tune a hyperparameter based on test mAP, the metric stops being unbiased.

### Q: Why do we need `splits.json`?

**Reproducibility** — a core principle in ML research.

**Problem:** Even with `seed=42` and `val_fraction=0.2`:
- sklearn updates → shuffle algorithm changes slightly → different split
- Dataset gains new images → study order differs → different split
- Python 3.10 vs 3.11 → different hash ordering → different split

Result: you report "val mAP = 0.75" but a teammate reruns and gets 0.72 because they have a different val set → endless arguments.

**Solution:** save the **materialized split result** (train/val study_id lists) instead of just the seed.

Benefits:
- **Fair model comparison**: YOLOv8n vs YOLOv8s measured on the same val set
- **Audit/reproduce paper**: reviewer verifies → recreates the exact val set
- **Refactor split code without losing comparability**: rewrite `splitter.py`, old models still comparable
- **Debug**: "why did image X predict wrong?" → check `splits.json` for train/val membership

Seed alone isn't enough — you must save the **materialized output** of the split.

---

## 5. `make validate` — Sanity check before training

### What it does

**Read-only, no data movement or mutation.** A gatekeeper step that verifies `data/processed/` matches the YOLOv8 format. Fail → `exit(1)` → you know immediately instead of crashing training 2 hours in.

### Data flow

```
Input:  data/processed/{images,labels}/{train,val,test}/
Output: (terminal report only, exit code 0/1)
```

### 6 checks ([validate.py](../src/spinexr/data/validate.py))

| # | Check | Fail type |
|---|-------|-----------|
| 1 | Every `.jpg` has a matching `.txt` | Error |
| 2 | Every `.txt` has a matching `.jpg` | Warning (orphan file) |
| 3 | Each label line has exactly 5 values | Error |
| 4 | `0 ≤ class_id < 7` | Error |
| 5 | Coordinates ∈ [0, 1] | Error |
| 6 | No degenerate bboxes (`w, h > 1e-6`) | Warning (YOLO may NaN) |

### Sample output

```
==================================================
Validation: train
==================================================
Images: 8400
Labels: 8400 (3200 empty / negative samples)
Total bboxes: 9876

Class distribution:
  [0] Osteophytes              :  3421 ( 34.6%)
  [1] Disc space narrowing     :  2103 ( 21.3%)
  ...

✓ All checks passed!
```

### Q: What are "empty labels"?

An empty `.txt` = `No finding` image (no lesions). YOLO treats these as **negative samples** so it learns "when the image looks normal, predict nothing". Important for the false positive rate!

### Q: Why validate if the code is already correct?

YOLOv8 errors are hard to debug. A crash at epoch 3 with `NaN loss` won't tell you label #2847 has `y_center=1.02`. Validate first → **fail fast** → fix quickly.

The class distribution also surfaces imbalance (e.g. `Vertebral collapse` at only 0.5%) → you may need class weights or focal loss during training.

---

## Full pipeline summary

```
┌──────────────┐
│ data/raw/    │  ← VinDr 37GB (DICOM + CSV)
└──────┬───────┘
       │ make organize  (shutil.move, instant)
       ▼
┌──────────────────────────────────┐
│ data/raw/                        │
│  ├─ annotations/*.csv            │
│  ├─ train_images/*.dicom         │
│  └─ test_images/*.dicom          │
└──────┬───────────────────────────┘
       │ make convert  (DICOM + VOI LUT + CLAHE → JPG)
       │ make labels   (normalize annotations: dedupe bboxes, collapse No-finding)
       ▼
┌──────────────────────────────────┐
│ data/interim/                    │
│  ├─ images/{train,test}/*.jpg    │
│  ├─ labels/{train}/*.txt         │
│  ├─ metadata_{train,test}.csv    │
│  └─ annotations_normalized_*.csv │
└──────┬───────────────────────────┘
       │ make split  (stratified by study_id)
       ▼
┌──────────────────────────────────┐
│ data/processed/                  │
│  ├─ images/{train,val,test}/     │
│  ├─ labels/{train,val}/          │
│  └─ splits.json                  │
└──────┬───────────────────────────┘
       │ make validate  (read-only, 6 checks)
       ▼
        ✓ Ready for make train
```

## Cross-cutting design principles

1. **Raw data is immutable** — never modify `data/raw/`. Every transformation produces new output in interim/processed.
2. **Idempotent** — each target can be re-run safely (checks whether output exists → skip).
3. **Fail fast** — validate before training to avoid wasting GPU time.
4. **Reproducibility** — fixed seed + save materialized output (`splits.json`).
5. **Medical priority** — recall > precision (every annotated bbox enters training), split by patient to prevent leakage.
6. **Separation of concerns** — organize (I/O), convert (image processing), labels (annotation parsing), split (sampling), validate (sanity check) — one responsibility per step, easy to debug/swap.
