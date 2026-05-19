# =============================================================================
# SpineXR AI - Docker image for GPU training
# =============================================================================
# Usage:
#   docker build -t spinexr:train .                    # Build
#
#   docker run --gpus all -v ./data:/app/data -v ./runs:/app/runs spinexr:train \
#       python scripts/train.py --prototype
#
# Production inference runs on Modal.com (see src/modal_app/), not Docker.
# =============================================================================

# ---------------------------------------------------------------------------
# Base: shared dependencies
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System deps for OpenCV and pydicom
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
COPY src/ src/

# ---------------------------------------------------------------------------
# Train: full dependencies + GPU support for model training
# ---------------------------------------------------------------------------
FROM base AS train

RUN pip install --no-cache-dir -e ".[dev]"

COPY configs/ configs/
COPY scripts/ scripts/
COPY tests/ tests/

# Default: toolchain smoke. Override with a real training command.
CMD ["python", "scripts/train.py", "--prototype", "--config", "configs/train_yolo11s_p2.yaml"]
