# Configuration Guide

Detailed explanation of configuration files in the SpineXR AI service.

---

## 1. Overview of config files

| File | Purpose | When to edit |
|---|---|---|
| `pyproject.toml` | Project metadata + dependencies + tool config | When adding/removing packages or changing tool settings |
| `configs/data.yaml` | Ultralytics YOLO dataset config | When changing data structure or number of classes |
| `configs/classes.yaml` | Class id ↔ label mapping (single source of truth) | When the class taxonomy changes |
| `configs/train_sparse_rcnn.yaml` | **Baseline** — Sparse R-CNN (MICCAI 2021, 33.15%) | When tuning the published-baseline reproduction |
| `configs/train_yolo11s_p2.yaml` | Challenger — YOLO11s + P2 head | When tuning the small-object challenger |
| `configs/train_rt_detr.yaml` | Challenger — RT-DETR-l | When tuning the transformer challenger |
| `configs/yolo11s-p2.yaml` | YOLO11+P2 model architecture (used by the YOLO11s+P2 train config) | When changing the P2 detection head structure |
| `configs/inference.yaml` | Runtime config for API/deploy | When changing confidence threshold, device |
| `.env` | Secrets + per-environment values | On each machine/environment |
| `.env.example` | Template for `.env` (committed to git) | When adding a new env var |
| `Makefile` | Shortcuts for commonly used commands | When adding a new workflow |
| `Dockerfile` + `docker-compose.yml` | Containerize training and API | When changing the runtime environment |

---

## 2. `pyproject.toml` — The heart of the project

### 2.1 Structure

```toml
[project]
name = "spinexr"
version = "0.1.0"
requires-python = ">=3.10,<3.12"
dependencies = [
    "ultralytics>=8.1.0,<9.0",   # core: needed for both training and inference
    "pydicom>=2.4.0",             # core: read DICOM files
    ...
]

[project.optional-dependencies]
deploy = [...]   # Modal, boto3, httpx — only when deploying to cloud
training = [...] # W&B — only when training
dev = [...]      # pytest, ruff, jupyter — only during development
```

### 2.2 How to install

```bash
pip install -e .                    # core deps only
pip install -e ".[dev]"             # core + dev tools
pip install -e ".[deploy]"          # core + Modal deployment stack
pip install -e ".[dev,deploy]"      # full local dev setup
pip install -e ".[training]"        # core + W&B logging
```

`-e` (editable install) — code changes take effect immediately, no reinstall needed.

---

## 3. Why not use `requirements-train.txt` + `requirements-serve.txt`?

This is a common pattern in many ML projects: split into two requirements files so the inference image is lighter than the training image. The pattern is **not wrong**, but `pyproject.toml` with optional dependencies solves the same problem **better**. Reasons:

### 3.1 Single source of truth

**With two requirements files:**
```
requirements-train.txt          requirements-serve.txt
ultralytics>=8.1.0              ultralytics>=8.1.0
pydicom>=2.4.0                  pydicom>=2.4.0
opencv-python-headless>=4.8.0   opencv-python-headless>=4.8.0
numpy>=1.24.0,<2.0              numpy>=1.24.0,<2.0
pandas>=2.0.0                   fastapi>=0.104.0
scikit-learn>=1.3.0             uvicorn[standard]>=0.24.0
matplotlib>=3.7.0               python-multipart>=0.0.6
seaborn>=0.12.0
jupyter>=1.0.0
fastapi>=0.104.0
uvicorn[standard]>=0.24.0
...
```

The core (ultralytics, pydicom, opencv, numpy) is **duplicated**. When updating the `numpy` version, both files must be edited. Sooner or later one gets forgotten → version drift → a "works on my machine" bug.

**With `pyproject.toml`:**
```toml
dependencies = [           # core - written once
    "ultralytics>=8.1.0",
    "pydicom>=2.4.0",
    "opencv-python-headless>=4.8.0",
    "numpy>=1.24.0,<2.0",
]

[project.optional-dependencies]
api = ["fastapi", "uvicorn"]   # only the differences
dev = ["pytest", "jupyter"]
```

Update numpy → edit in one place → all four environments use the new version.

### 3.2 More flexible combinations

With two requirements files, each environment combination = one more file:

```
requirements-train.txt
requirements-serve.txt
requirements-train-dev.txt    ← train + jupyter + pytest
requirements-serve-dev.txt    ← serve + pytest
requirements-deploy.txt       ← Modal + boto3
```

The more files, the more inconsistencies. With `pyproject.toml`, groups **compose freely**:

```bash
pip install -e ".[dev]"             # train + dev tools
pip install -e ".[deploy]"          # Modal deployment
pip install -e ".[training]"        # W&B logging
pip install -e ".[dev,deploy]"      # train + deploy + dev tools (CI)
pip install -e ".[dev,deploy,training]" # full stack
```

No need to create new files when adding a combination.

### 3.3 Centralized package metadata + tool config

`pyproject.toml` contains not just dependencies, but also:

```toml
[project]
name = "spinexr"
version = "0.1.0"
requires-python = ">=3.10,<3.12"   # enforce Python version
authors = [...]
license = {...}

[tool.setuptools.packages.find]
where = ["src"]                     # auto-install the "spinexr" package

[tool.ruff]
target-version = "py311"
line-length = 100

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
```

With `requirements.txt` you also need:
- `setup.py` or `setup.cfg` for package metadata
- `.ruffrc` for ruff config
- `pytest.ini` for pytest config
- `MANIFEST.in` for package data

→ 4-5 scattered files instead of one.

### 3.4 Editable install + import resolution

```bash
pip install -e .
```

After this command, `import spinexr` works everywhere on your machine — no need to add `sys.path.append("src")` at the top of every script. Pure `requirements.txt` cannot do this (needs `setup.py`).

### 3.5 Modern standard (PEP 621)

- `requirements.txt` is a pattern from the 2010s with no official spec
- `pyproject.toml` is **PEP 517/518/621**, officially endorsed by Python.org
- The modern tool ecosystem (`uv`, `poetry`, `pdm`, `hatch`, `rye`) all use `pyproject.toml`

### 3.6 When should you STILL use `requirements.txt`?

`pyproject.toml` declares **version ranges** (e.g. `numpy>=1.24,<2.0`). Production deployments need to **lock exact versions** for reproducibility:

```
# requirements.lock (generated)
numpy==1.26.4
ultralytics==8.1.42
pydicom==2.4.4
...
```

Common pattern: `pyproject.toml` for **declaration**, a lock file for **production deploy**. The lock file is generated by `pip-compile`, `uv pip compile`, or `poetry lock` — not written by hand.

```bash
# Generate lock file
uv pip compile pyproject.toml -o requirements.lock

# Production install
pip install -r requirements.lock
```

**Do not** write `requirements.txt` by hand — that is the worst of both worlds.

### 3.7 Comparison summary

| Criterion | 2 × requirements.txt | pyproject.toml |
|---|---|---|
| Single source of truth | ❌ duplicated core deps | ✅ |
| Flexible env combinations | ❌ new file per combination | ✅ free composition |
| Package metadata | ❌ needs `setup.py` | ✅ integrated |
| Tool config (ruff, pytest) | ❌ separate files | ✅ integrated |
| Editable install | ❌ | ✅ |
| Modern standard | ❌ ad-hoc | ✅ PEP 621 |
| Production lock | ❌ maintain manually | ✅ generated from pyproject |

### 3.8 Lighter images — still achievable

The main concern with the two-requirements pattern is: each environment should not include the others' heavy deps (e.g., a deploy-only environment shouldn't ship pandas/jupyter/matplotlib). With `pyproject.toml` + Docker multi-stage, you still get this:

```dockerfile
# Dockerfile (multi-stage)
FROM python:3.11-slim AS base
COPY pyproject.toml .

# Training stage: full install
FROM base AS train
RUN pip install -e ".[dev]"
CMD ["python", "scripts/train.py", ...]
```

This project's actual inference path runs on Modal.com serverless (see `src/modal_app/`), which builds its own minimal image inside the Modal Image definition — no local Docker `api` stage needed. The Docker setup here is train-only.

→ The "lighter image" benefit of the two-requirements pattern is **fully preserved**, without losing the other benefits of `pyproject.toml`.

---

## 4. `configs/*.yaml` — Hyperparameters separated from code

### 4.1 `data.yaml` — Dataset descriptor

```yaml
path: ../data
train: splits/train.txt   # path-list (one image path per line, relative to `path`)
val:   splits/val.txt
test:  splits/test.txt
nc: 7                     # number of classes
names:
  0: Osteophytes
  1: Disc space narrowing
  ...
```

This is the **required** format for Ultralytics. YOLO reads this file to find the dataset and its classes.

> **Path-list layout (AI-05 onward):** images live in `data/interim/images/{train,test}/` and labels in `data/interim/labels/{train,test}/`; the `data/splits/*.txt` files enumerate which images belong to each split (one path per line). YOLO derives label paths automatically by replacing `images/` → `labels/` and `.jpg` → `.txt`. There is no `data/processed/` directory — the earlier AI-03 pipeline that copied per-split image trees was dropped; see [docs/data_pipeline.md](data_pipeline.md) for the rationale.

### 4.2 `train_*.yaml` — Pipeline training configs

There is no single `train.yaml` — each of the three benchmarked pipelines has its own file. All three share the **same data split** (seed=42 hardcoded in `src/spinexr/constants.py`); they differ in architecture, optimizer, and a few augmentation knobs.

**Common (anatomy-driven, identical across pipelines):**
```yaml
imgsz: 1024              # X-rays need high resolution
hsv_h: 0.0; hsv_s: 0.0   # grayscale — no colour signal
flipud: 0.0              # no vertical flip — spine has top/bottom anatomy
fliplr: 0.5              # horizontal flip OK (bilateral symmetry)
mosaic: 0.0; mixup: 0.0  # both off — destroy vertical anatomical axis
erasing: 0.0             # could wipe rare-class lesions
```

**Per-pipeline differences:**
| Knob | Baseline (Sparse R-CNN) | YOLO11s+P2 | RT-DETR-l |
|---|---|---|---|
| `model` | SparseRCNN-ResNet50 (mmdet) | `configs/yolo11s-p2.yaml` | `rtdetr-l.pt` |
| `batch` | 4 (+grad-accum 4 → eff 16) | 8 | 4 |
| `epochs` | 36 (3× schedule) | 120 | 100 |
| `optimizer` | AdamW | AdamW | AdamW |
| `lr0` | 2.5e-5 | 3e-4 | 1e-4 |
| `freeze` | backbone lr_mult 0.1 | 10 (layers 0..9) | 10 (stage 1) |
| `loss/cls` | FocalLoss γ=2 α=0.25 | YOLO BCE (global cls=1.0) | DETR hardcoded Focal |
| `framework` | MMDetection | Ultralytics YOLO | Ultralytics RTDETR |

### 4.3 `inference.yaml` — Runtime config

```yaml
weights_path: runs/spinexr/weights/best.pt
device: cpu              # switch to "cuda:0" when a GPU is available
conf_threshold: 0.25     # only show detections with conf > 25%
iou_threshold: 0.45      # NMS threshold
imgsz: 1024
max_det: 50

api_host: 0.0.0.0
api_port: 8000

modal_gpu: "T4"
modal_timeout: 60
```

### 4.4 Why separate config from code?

- **Easier experimentation:** changing a hyperparameter does not require editing Python code → no risk of breaking logic
- **Reproducibility:** each training run saves its config file → you know exactly what settings were used
- **Cleaner code review:** a PR that changes a hyperparameter only diffs YAML, not mixed with code changes
- **A/B testing:** easy to create `train_v2.yaml`, `train_aggressive.yaml` for comparison

---

## 5. `.env` vs `.env.example`

### Structure

```bash
# .env.example (committed to git — template)
PINECONE_API_KEY=your-pinecone-api-key-here
S3_BUCKET_NAME=spinexr-uploads
...

# .env (NOT committed — gitignored)
PINECONE_API_KEY=pcsk_xxxxxxxxxxxxxxxxxxxxxx
S3_BUCKET_NAME=spinexr-uploads-dev
...
```

### Rules

- **`.env.example`** = template with dummy values, committed to git so the team knows which env vars are needed
- **`.env`** = real values, different on each machine/environment, never committed
- When adding a new env var: update `.env.example` in the same commit so the team stays in sync

### Why do we need `.env.example`?

If there is only `.env` (gitignored), new team members won't know which env vars to set. They'd have to read the entire codebase looking for `os.environ.get(...)` → tedious and error-prone.

`.env.example` is a **contract**: it lists every required env var, with comments explaining each one.

---

## 6. `Makefile` — Workflow shortcuts

Acts as the "single entry point" for all workflows:

```makefile
make setup       # Create venv + install dependencies
make data        # Data pipeline: organize → convert → labels → split
make train       # Train the YOLO model
make deploy      # Deploy to Modal.com
make docker-*    # Docker workflows (build, train, api)
make lint        # Run ruff
make test        # Run pytest
make clean       # Remove cache, runs, build artifacts
```

Benefits:
- New contributors only need `make setup` → no need to read long docs
- Target names are short, easier to remember than full commands
- Dependencies between targets are handled by Make

Code quality (lint, format) is now an opt-in step — run `make lint` and `make test` before pushing.

---

## 7. Relationships between config files

```
                    ┌──────────────────┐
                    │  pyproject.toml  │  ← package + deps + tool config
                    └────────┬─────────┘
                             │ install
                             ▼
                    ┌──────────────────┐
                    │   .venv / venv   │
                    └────────┬─────────┘
                             │
              ┌──────────────┼──────────────┐
              │              │              │
              ▼              ▼              ▼
      ┌─────────────┐ ┌───────────┐ ┌──────────────┐
      │ Makefile    │ │  scripts/ │ │  Dockerfile  │
      │ shortcuts   │ │  train.py │ │  multi-stage │
      └──────┬──────┘ │  ...      │ └──────────────┘
             │        └─────┬─────┘
             │              │ reads
             ▼              ▼
      ┌─────────────────────────┐
      │  configs/*.yaml         │ ← hyperparameters
      │  .env                   │ ← secrets + per-env
      └─────────────────────────┘
```

In short:
- `pyproject.toml` = **what to install**
- `configs/*.yaml` = **how to train/infer**
- `.env` = **secrets + environment-specific**
- `Makefile` + `Dockerfile` = **how to run**
