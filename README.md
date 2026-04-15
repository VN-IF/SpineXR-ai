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

`make setup` creates `.venv/`, installs all dependencies (core + api + dev), and installs pre-commit hooks.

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

### Local (requires GPU)

```bash
make train
```

This runs `scripts/train.py` which uses `configs/train.yaml` and `configs/data.yaml`.

Key hyperparameters (edit `configs/train.yaml`):

| Parameter | Value | Reason |
|-----------|-------|--------|
| `model` | yolov8m.pt | Medium — good accuracy/speed tradeoff |
| `imgsz` | 1024 | High resolution needed for spine details |
| `epochs` | 150 | With early stopping (`patience: 30`) |
| `flipud` | 0.0 | Never flip vertically — spine has up/down semantics |
| `mosaic` | 0.0 | Disabled — destroys anatomical context |
| `fl_gamma` | 1.5 | Focal loss for 46.9x class imbalance |

Model weights are saved to `runs/spinexr/weights/best.pt`.

### Prototype run (500-image subset)

```bash
python scripts/train.py --prototype
```

Useful for validating the pipeline before full training.

### Docker (GPU required)

```bash
make docker-build   # Build image once
make docker-train   # Run training in container
```

---

## 5. Inference API

### Local

```bash
uvicorn spinexr.inference.app:app --host 0.0.0.0 --port 8000
```

### Docker

```bash
make docker-api
```

API available at `http://localhost:8000`.

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/predict` | Detect lesions in JPG/PNG |
| `POST` | `/predict/dicom` | Detect lesions in DICOM file |

Example:

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@path/to/xray.jpg"
```

---

## 6. Deploy to Modal.com

### Prerequisites

```bash
pip install modal
modal token new    # Opens browser to authenticate
```

Or set `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` in `.env`.

### Upload model weights to Modal Volume

After training, upload `best.pt` to Modal's persistent storage:

```bash
modal run src/spinexr/deploy/modal_app.py \
  --local-path runs/spinexr/weights/best.pt
```

### Deploy

```bash
make deploy
# or
modal deploy src/spinexr/deploy/modal_app.py
```

### Dev mode (hot reload)

```bash
modal serve src/spinexr/deploy/modal_app.py
```

Modal will print the public URL of the deployed API.

---

## 7. Development

```bash
make lint    # Run ruff linter + formatter
make test    # Run pytest
```

### Project structure

```
SpineXR-ai/
├── configs/           # YAML configs for data, training, inference
├── src/spinexr/       # Core Python package
│   ├── data/          # DICOM conversion, annotation parsing, splitting
│   ├── training/      # Training and evaluation
│   ├── inference/     # FastAPI app and predictor
│   ├── retrieval/     # Pinecone embeddings and search
│   └── deploy/        # Modal.com serverless deployment
├── scripts/           # CLI entry points (called by Makefile)
├── notebooks/         # EDA and analysis
├── tests/             # pytest
└── data/              # Gitignored — never committed
```

---

## License

Source code: MIT. Dataset: [PhysioNet Restricted Health Data License](https://physionet.org/content/vindr-spinexr/view-license/1.0.0/).
