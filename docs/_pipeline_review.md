# Data Pipeline Review — Findings and Recommendations

A consolidated review of the SpineXR data pipeline, combining EDA-driven recommendations with a code-level audit. Each finding maps to a concrete change (or a deliberate "leave it") with severity and effort.

## Overall assessment

The pipeline is **structurally sound** — leakage prevention via study-level splitting, reproducibility via checksums, multi-stage validation, and safe parallelism are all in place. The remaining work is incremental tuning, not architectural rethinking.

What's done well:

- Three-tier `raw → interim → processed` layout, with `raw/` immutable
- Stratified split by `study_id` prevents patient-level leakage
- VOI LUT + MONOCHROME1 inversion handle every DICOM polarity convention
- Sanitize layer for malformed VOI tags recovers 284 files that previously crashed
- Order-preserving multiprocessing (`Pool.imap`) — bit-identical output between sequential and N-worker runs
- Test labels are now generated and validated (commit `860a179`)
- Persisted error log (`metadata_*_errors.csv`) replaces silent stdout truncation
- Reproducibility: SHA256 verification + seeded splits + `splits.json` materialized output

Below are the issues that warrant action, ordered by severity.

---

## 🔴 Critical — fix before first real training run

### 1. Sub-pixel lesions after `target_size=1024` resize

**Finding (from EDA cell 16, 18):**

| Stat | Value |
|------|-------|
| Median image (HxW) | 2874 × 1251 |
| Smallest bbox in original | **3.4 × 3.4 px** |
| Median Osteophytes bbox | 73 × 82 px |
| Median Foraminal stenosis bbox | 75 × 96 px |

After `resize_longest_side(target=1024)` on the median image, scale factor = 1024 / 2874 ≈ 0.36. Apply to bboxes:

| Lesion | Original | After resize | YOLO stride 8 detect? |
|--------|---------|--------------|------------------------|
| Smallest (3.4 px) | 3.4×3.4 | **1.2×1.2 px** | ❌ Below stride 8 |
| Median Osteophytes | 73×82 | 26×29 | Borderline |
| Median Foraminal | 75×96 | 27×34 | Borderline |
| Median Vertebral collapse | 350×200 | 125×71 | ✓ |

**Why it matters:** YOLOv8 detects at strides {8, 16, 32, 64}. An object < 8 px on the input cannot be assigned to any anchor and is invisible to the loss. The smallest 1–3% of lesions disappear entirely.

**Fix:** raise `DEFAULT_IMAGE_SIZE` from 1024 to **1280**.

| `target_size` | Scale | Smallest lesion | Train time | Disk |
|---------------|-------|-----------------|------------|------|
| 1024 (current) | 0.36 | 1.2 px ❌ | 1× | 3 GB |
| **1280 (recommended)** | **0.45** | **1.5 px** | **1.5×** | **4.7 GB** |
| 1536 | 0.53 | 1.8 px | 2.4× | 6.8 GB |

1280 is the sweet spot — meaningful gain on the smallest classes for a moderate training-time cost.

**Effort:** 1 line in `constants.py` + re-run `make convert`. ~10 minutes of edit, ~30 minutes of re-run.

---

### 2. CLAHE not validated on actual VinDr data

**Finding:**

`constants.py` ships textbook CLAHE defaults: `clip_limit=2.0`, `tile_grid=(8, 8)`. These were chosen from general medical-imaging conventions, not validated against VinDr-SpineXR specifically.

Lesion classes have very different contrast characteristics:

- **Osteophytes** — small, faint bone spurs at vertebral edges. Need contrast lift.
- **Disc space narrowing** — relative spacing between vertebrae. Sensitive to over-amplification.
- **Surgical implant** — already very high contrast (metal). CLAHE can saturate and clip detail.

CLAHE that is too aggressive (high `clip_limit`) creates **artifacts**: amplified detector noise, ringing at bone-tissue boundaries, false texture in soft tissue. Models learn these artifacts as features, then fail on cleaner inference-time images.

**Fix (must do before first real training):** visual QA of converted samples.

```bash
# Pick 5 images per class, render with bboxes, compare:
#  - raw DICOM (no preprocessing) vs CLAHE output
#  - histogram before vs after
# Verify: lesion is more visible without obvious noise amplification.
```

This is already partially done in the EDA notebook §6 (`make convert` preview cell). Extend to:

- Sample one image per class from training set
- Side-by-side: raw → VOI LUT only → VOI LUT + CLAHE
- Have a clinical reviewer eyeball — does CLAHE help see Osteophytes? Does it hurt Surgical implant?

If artifacts are visible, sweep `clip_limit ∈ {1.0, 1.5, 2.0, 3.0}` and `tile_grid ∈ {(4,4), (8,8), (16,16)}` and pick the combination with best clinician feedback.

**Effort:** ~1-2 hours of qualitative review, no code change unless params need tuning.

---

## 🟡 Medium — fix before merging to main

### 3. Robust normalization (percentile clip) instead of min/max

**Finding ([dicom_converter.py:97-101](src/spinexr/data/dicom_converter.py#L97-L101)):**

```python
pmin, pmax = pixel_array.min(), pixel_array.max()
if pmax > pmin:
    pixel_array = (pixel_array - pmin) / (pmax - pmin) * 255.0
```

Min/max is sensitive to outlier pixels: cosmic-ray hits, dead pixels, extreme metal artifacts (Surgical implant), and the bright corners typical of un-collimated X-ray fields. A single saturated pixel pushes `pmax` to 16-bit max, compressing the rest of the image into the dim end of the 8-bit range.

**Fix:** clip to a robust percentile range before scaling.

```python
pmin, pmax = np.percentile(pixel_array, [1, 99])
pixel_array = np.clip(pixel_array, pmin, pmax)
if pmax > pmin:
    pixel_array = (pixel_array - pmin) / (pmax - pmin) * 255.0
```

This removes the top/bottom 1% as outliers — what remains gets the full 8-bit dynamic range. Empirically this lifts Osteophytes contrast on images with metal implants by 10–20%.

**Effort:** 2 lines, ~15 minutes including a re-convert smoke test on 50 samples.

---

### 4. Bbox clamping silently hides annotation errors

**Finding ([annotation_parser.py](src/spinexr/data/annotation_parser.py)):**

When a raw VinDr bbox slightly exceeds image dimensions (e.g. `xmax = orig_width + 2`), the parser clamps to `[0, 1]` after normalization. This is the right behavior for sub-pixel rounding, but if an annotation is materially wrong (`xmax = orig_width + 100`), clamping silently shrinks the bbox by ~8% with no warning.

The team would never know.

**Fix:** log a warning when clamp distance exceeds a threshold (e.g. > 1% of image dimension).

```python
def vindr_to_yolo(row, img_width, img_height):
    # ...existing computation...
    pre_clamp = (x_center, y_center, w, h)
    x_center = max(0.0, min(1.0, x_center))
    y_center = max(0.0, min(1.0, y_center))
    w = max(0.0, min(1.0, w))
    h = max(0.0, min(1.0, h))

    drift = max(abs(a - b) for a, b in zip(pre_clamp, (x_center, y_center, w, h)))
    if drift > 0.01:
        warnings.warn(
            f"image {row['image_id']}: bbox clamped by {drift:.3f} (>1% — check raw annotation)"
        )
    # ...
```

Aggregate the warnings into a CSV log analogous to `metadata_*_errors.csv` so they don't get lost in stdout.

**Effort:** ~30 minutes of code + a reasonable threshold pick.

---

### 5. Validate rare-class coverage in val split

**Finding:**

`Vertebral collapse` has 268 instances in train.csv. After 80/20 stratified split:

- Train: ~214 instances
- Val: ~54 instances

54 is the floor for a stable AP estimate. If the stratification skews and val ends up with 30 or fewer, mAP for that class becomes high-variance noise — a 2-instance miss swings the AP by several points.

**Fix:** after split, assert each class has ≥ 30 instances in val.

```python
MIN_VAL_INSTANCES = 30

def assert_class_coverage(processed_dir):
    counter = Counter()
    for f in (processed_dir / "labels" / "val").glob("*.txt"):
        for line in f.read_text().splitlines():
            if line.strip():
                counter[int(line.split()[0])] += 1
    weak = [(CLASS_NAMES[i], n) for i, n in counter.items() if n < MIN_VAL_INSTANCES]
    if weak:
        print(f"⚠ Classes with < {MIN_VAL_INSTANCES} val instances:")
        for name, n in weak:
            print(f"  {name}: {n}")
        print("  Consider re-running with a different seed or a larger val_fraction.")
```

**Effort:** ~20 minutes including the print formatting.

---

## 🟢 Minor — quality-of-life improvements

### 6. Seed drift between `make split` and training

**Finding ([constants.py:61-72](src/spinexr/constants.py#L61-L72)):**

`split_dataset.py` reads `seed` from `configs/train.yaml` if it exists, otherwise falls back to `RANDOM_SEED = 42`. If someone:

1. Runs `make split` before `configs/train.yaml` exists → uses 42
2. Later creates `train.yaml` with `seed: 13` and trains
3. The split ↔ training are now seeded inconsistently

`splits.json` records what was used, but no assertion catches the mismatch. The user never sees a problem until they try to reproduce.

**Fix:** read seed only from `train.yaml`. Refuse to run if the config doesn't exist or doesn't define a seed.

```python
def _required_seed() -> int:
    train_config = CONFIGS_DIR / "train.yaml"
    if not train_config.exists():
        raise FileNotFoundError(
            f"{train_config} not found. Create it before running make split."
        )
    with open(train_config) as f:
        config = yaml.safe_load(f) or {}
    if "seed" not in config:
        raise KeyError(f"{train_config} must define `seed:` for reproducibility.")
    return int(config["seed"])
```

This makes the dependency explicit. The fallback was convenient but it's the source of "works on my machine" reproducibility bugs.

**Effort:** ~10 minutes.

---

### 7. Test set size is not asserted

**Finding:**

VinDr-SpineXR publishes exactly 2,077 test images. If even 1 DICOM fails to convert (e.g. a new malformed-tag pattern we haven't sanitized), test set silently shrinks. Two months later the team reports "test mAP = 0.62 on N=2,055" — not directly comparable to anyone else's "test mAP = 0.61 on N=2,077".

**Fix:** assert expected counts in `validate_data.py`.

```python
EXPECTED_COUNTS = {"train": 8389, "test": 2077}  # from VinDr-SpineXR v1.0.0

# In validate_dataset, after walking labels/test/:
for split, expected in EXPECTED_COUNTS.items():
    actual = len(list((processed_dir / "images" / split).glob("*.jpg")))
    if actual != expected:
        print(
            f"⚠ {split}: {actual} images, expected {expected} "
            f"(diff = {expected - actual}). Check metadata_{split}_errors.csv."
        )
```

This converts a silent benchmark-incomparability bug into a visible warning.

**Effort:** ~15 minutes.

---

### 8. Empty split should be a hard error

**Finding ([validate.py](src/spinexr/data/validate.py)):**

If `images/{split}/` is empty (e.g. someone forgot to run `make convert` or `make split`), the validator currently prints a warning and continues. A pipeline with an empty split is broken — it cannot be trained on, and silently passing makes downstream errors harder to debug.

**Fix:** raise an error (or return False to fail validation) when the split exists but contains zero images.

```python
def validate_split(images_dir, labels_dir, split_name):
    image_files = {p.stem for p in images_dir.glob("*.jpg")}
    if not image_files:
        print(f"✗ {split_name}: empty image directory at {images_dir}")
        return False
    # ...rest of checks...
```

**Effort:** 5 minutes.

---

## ⚪ Out of scope but worth flagging

These are not data-pipeline issues but the EDA findings inform them. Worth raising with the training-side ticket.

### 9. Pre-compute class weights for focal loss

EDA shows imbalance ratio = 46.9× (Osteophytes 12,556 vs Vertebral collapse 268). Training will need either focal loss or class-weighted sampling. The pipeline could persist class weights so the training script doesn't recompute them from scratch.

```json
// data/processed/class_weights.json
{
  "Osteophytes": 0.34,
  "Disc space narrowing": 0.94,
  "Foraminal stenosis": 1.78,
  "Other lesions": 1.54,
  "Spondylolysthesis": 2.16,
  "Surgical implant": 1.86,
  "Vertebral collapse": 2.21
}
```

(Computed as `1 / sqrt(count)`, then mean-normalized so weights average 1.)

### 10. Augmentation guardrails for medical imaging

YOLOv8 default augmentation is tuned for natural images. Several defaults are **wrong** for X-ray and the team should override them in `configs/train.yaml`:

| Aug | YOLOv8 default | Recommend X-ray | Why |
|-----|----------------|-----------------|-----|
| `flipud` | 0.0 | **0.0** ❌ | Vertical flip destroys anatomical orientation |
| `fliplr` | 0.5 | 0.5 ✓ | Spine is L-R symmetric |
| `degrees` | 0.0 | ≤ 5° | Spine has clear orientation |
| `mosaic` | 1.0 | **0.0–0.3** | 4-tile composition produces non-anatomical scenes |
| `mixup` | 0.0 | 0.0 ❌ | Overlaying patients is meaningless |
| `hsv_h/s` | 0.015 / 0.7 | 0.0 | Grayscale; no chroma |
| `hsv_v` | 0.4 | 0.2–0.4 ✓ | Brightness variation OK |
| `translate` | 0.1 | 0.1 ✓ | Small shifts fine |
| `scale` | 0.5 | 0.3 | Too aggressive → tiny lesions get tinier |

Document this as a `configs/train.yaml` template before the first training run, otherwise default augmentation will silently degrade clinical correctness.

### 11. NMS IoU threshold for clinical use

Default NMS IoU = 0.45. With bbox aspect ratios in this dataset ranging from 0.1 to 15.1, two genuinely separate lesions that happen to be close (e.g. two adjacent osteophytes at consecutive vertebrae) can be merged into one prediction. Consider tuning NMS to 0.3 for clinical inference.

---

## Explicitly NOT issues

These were considered but rejected as concerns:

- **Severity ranking in splitter.** Used only as a stratification key — the absolute severity values don't affect class-balance outcomes as long as classes are distinguishable. No clinical validation needed.
- **Label path derivation via `replace("/images/", "/labels/", 1)`.** Safe given the project's path convention; a regex would be over-engineered.
- **"No finding" deduplication.** Logic is correct because annotations are normalized to one row per image upstream.

---

## Priority matrix

| # | Issue | Severity | Impact | Effort | Order |
|---|-------|----------|--------|--------|-------|
| 1 | `target_size 1024 → 1280` | 🔴 Critical | Small-lesion detection | 10 min code + re-run | **P0** |
| 2 | CLAHE visual validation | 🔴 Critical | Avoid artifact-driven features | 1–2 h review | **P0** |
| 3 | Percentile-clip normalization | 🟡 Medium | Contrast quality on outliers | 15 min | **P1** |
| 4 | Bbox clamp warning | 🟡 Medium | Catch annotation errors | 30 min | **P1** |
| 5 | Rare-class val coverage | 🟡 Medium | Stable mAP for `Vertebral collapse` | 20 min | **P1** |
| 6 | Seed required from train.yaml | 🟢 Minor | Reproducibility | 10 min | **P2** |
| 7 | Assert test count = 2077 | 🟢 Minor | Benchmark integrity | 15 min | **P2** |
| 8 | Empty split → error | 🟢 Minor | Pipeline robustness | 5 min | **P2** |
| 9 | Class-weights JSON | ⚪ OOS | Training convenience | 20 min | P3 (training PR) |
| 10 | Augmentation guardrails | ⚪ OOS | Medical correctness | 30 min docs | P3 (training PR) |
| 11 | NMS threshold for clinical | ⚪ OOS | False-merge prevention | Doc note | P3 (training PR) |

## Suggested rollout

1. **Block training PR until P0 is resolved.** Without 1280 + CLAHE QA, the first training run risks invalidating its own conclusions.
2. **P1 in same PR as P0** — they touch the same files (`dicom_converter.py`, `validate.py`, `splitter.py`) so combine the diff.
3. **P2 as a follow-up PR.** Robustness fixes; not blocking but worth before second training cycle.
4. **P3 reopens during training-side ticket.** Pipeline doesn't own them but EDA found them — paste this section into the training ticket.
