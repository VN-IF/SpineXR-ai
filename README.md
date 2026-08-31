# SpineXR AI

AI-powered spinal X-ray abnormality detection using YOLOv8.

Detects 7 lesion categories from the [VinDr-SpineXR](https://physionet.org/content/vindr-spinexr/1.0.0/) dataset:
Osteophytes, Disc space narrowing, Foraminal stenosis, Other lesions, Spondylolysthesis, Surgical implant, Vertebral collapse.

---

## Requirements

- Python 3.10–3.11
- NVIDIA GPU (for training) — CPU works for inference only
- [Docker](https://docs.docker.com/get-docker/) + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) (optional, for Docker workflow)

---

## 1. Setup

### Clone and create environment

```bash
git clone <repo-url>
cd SpineXR-ai

make setup
```

`make setup` creates `.venv/` and installs all dependencies (core + api + dev).

Then activate the virtual environment:

```bash
# Windows
source .venv/Scripts/activate

# Linux / macOS
source .venv/bin/activate
```

### Environment variables

```bash
cp .env.example .env
```

Edit `.env` and fill in:

```
PINECONE_API_KEY=...     # for similar-case retrieval (optional)
MODAL_TOKEN_ID=...       # for Modal.com deployment
MODAL_TOKEN_SECRET=...   # for Modal.com deployment
```

---

## 2. Download Dataset

The VinDr-SpineXR dataset requires a [PhysioNet](https://physionet.org) account and credentialed access.

1. Register at [physionet.org](https://physionet.org) and complete CITI training
2. Request access to [VinDr-SpineXR v1.0.0](https://physionet.org/content/vindr-spinexr/1.0.0/)
3. Download and place files so the structure matches:

```
data/
├── annotations/
│   ├── train.csv
│   └── test.csv
├── train_images/      # 8,389 DICOM files
└── test_images/       # 2,077 DICOM files
```

> **Important:** The dataset is under PhysioNet Restricted License. Never commit data to git or upload to public storage.

---

## 3. Data Pipeline

Run the full pipeline in one command:

```bash
make data
```

Or step by step:

```bash
make organize   # Move data/ → data/raw/, create interim/ and processed/
make convert    # Convert DICOM → JPG with CLAHE enhancement
make labels     # Generate YOLO labels from VinDr annotations
make split      # Split by study_id into train/val (80/20)
make validate   # Verify dataset integrity
```

### Output structure after pipeline

```
data/
├── raw/           # Original DICOMs (untouched)
├── interim/
│   └── images/    # Converted JPGs (1024px longest side, CLAHE)
└── processed/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── labels/
        ├── train/ # YOLO .txt files
        ├── val/
        └── test/
```

---

## 4. Training

Three pipelines are benchmarked on the **identical** train/val split
(seed=42, study-level stratified — see [src/spinexr/constants.py](src/spinexr/constants.py) `RANDOM_SEED`). Sparse R-CNN is the published baseline; the others are reported as Δ-mAP@0.5 versus it.

| Pipeline | Role | Experiment config |
|---|---|---|
| **Sparse R-CNN** | Baseline (MICCAI 2021, 33.15% mAP@0.5) | _published; not yet reproduced — needs the mmdet adapter_ |
| **YOLO11s + P2** | Challenger — small-object head | [configs/experiments/E001_yolo11s_p2_baseline.yaml](configs/experiments/E001_yolo11s_p2_baseline.yaml) |
| **RT-DETR-l** | Challenger — global attention | [configs/experiments/E002_rtdetr_l_baseline.yaml](configs/experiments/E002_rtdetr_l_baseline.yaml) |

```bash
make exp                         # lists the available experiments
make exp CONFIG=configs/experiments/E001_yolo11s_p2_baseline.yaml
make eval RUN=<run_id>           # score it with the shared evaluator
```

Each run writes a self-contained `experiments/runs/<run_id>/` holding its resolved config, per-epoch metrics, evaluation and provenance — git commit, dataset split hashes, library versions and GPU. See [docs/training.md](docs/training.md).

### Toolchain smoke (500-image subset, ~5 min)

```bash
make exp CONFIG=configs/experiments/E000_smoke.yaml
```

Verifies the Ultralytics + dataset + W&B + callback wiring works end-to-end. NOT representative of any benchmarked pipeline — use `make sanity` (overfit-1-batch) for the correctness signal before a multi-hour run.

### Docker (GPU required)

```bash
make docker-build   # Build image once
make docker-train   # Run training in container
```

---

## 5. Deploy to Modal.com

### Prerequisites

```bash
pip install modal
modal token new    # Opens browser to authenticate
```

Or set `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` in `.env`.

### One-time per-environment setup

Staging and production are physically isolated Modal apps (`spinexr-inference-staging`
vs `spinexr-inference-prod`) and read **different** secrets. Create six secrets total
(three names × two envs):

```bash
# Staging
modal secret create spinexr-aws-staging      AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=... AWS_REGION=us-east-1 S3_BUCKET_NAME=spinexr-uploads-staging
modal secret create spinexr-auth-staging     BACKEND_SERVICE_TOKEN=... BACKEND_CALLBACK_TOKEN=... MODEL_VERSION=yolo11s-p2-2026-05-18
modal secret create spinexr-pinecone-staging PINECONE_API_KEY=... PINECONE_INDEX_NAME=spinexr-cases-staging

# Prod
modal secret create spinexr-aws-prod         AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=... AWS_REGION=us-east-1 S3_BUCKET_NAME=spinexr-uploads-prod
modal secret create spinexr-auth-prod        BACKEND_SERVICE_TOKEN=... BACKEND_CALLBACK_TOKEN=... MODEL_VERSION=yolo11s-p2-2026-05-18
modal secret create spinexr-pinecone-prod    PINECONE_API_KEY=... PINECONE_INDEX_NAME=spinexr-cases-prod
```

### Upload model weights to Modal Volume

After training, upload `best.pt` to Modal's persistent storage:

```bash
modal run src/modal_app/app.py::upload_weights \
  --local-path experiments/runs/<run_id>/weights/best.pt
```

### Deploy

```bash
make deploy-staging     # MODAL_ENV=staging modal deploy ...
make deploy-prod        # confirms y/N before deploying
```

Each target deploys BOTH apps (`app.py` for the inference endpoint and
`indexer.py` for the AI-12 training-set indexer). Modal prints the public
URL of the inference endpoint.

### Dev mode (hot reload)

```bash
make serve-local        # modal serve, staging secrets/volume
```

### Smoke test

After a deploy, hit the endpoint with a known-good S3 key:

```bash
make smoke-test \
  URL=https://USER--spinexr-inference-staging-spinexrinference-predict.modal.run \
  TOKEN="$BACKEND_SERVICE_TOKEN" \
  S3_KEY=cases/test/uploads/sample.jpg
```

The script POSTs the request, waits for the synchronous pipeline to finish,
and asserts `status: ok` in the response. Non-zero exit code on any failure.

---

## 6. Development

```bash
make lint    # Run ruff linter + formatter
make test    # Run pytest
```

### Project structure

```
SpineXR-ai/
├── configs/
│   ├── base/          # shared defaults, one file (extends: takes one parent)
│   ├── models/        # one per architecture
│   └── experiments/   # one per experiment — usually 8-15 lines
├── experiments/runs/  # one self-contained folder per run; the scientific record
├── src/spinexr/
│   ├── data/          # DICOM conversion, annotation parsing, splitting
│   └── experiments/   # config chain, run dirs, shared evaluator, adapters
├── src/modal_app/     # Modal: inference endpoint, training-set indexer, GPU training
├── scripts/           # CLI entry points (called by Makefile)
├── docs/superpowers/  # design spec + implementation plan
├── notebooks/         # EDA and analysis
├── tests/             # pytest
└── data/              # Gitignored — never committed
```

---

## License

Source code: MIT. Dataset: [PhysioNet Restricted Health Data License](https://physionet.org/content/vindr-spinexr/view-license/1.0.0/).
