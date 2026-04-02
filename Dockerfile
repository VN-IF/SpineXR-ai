# =============================================================================
# SpineXR AI - Multi-stage Docker build
# =============================================================================
# Usage:
#   docker build -t spinexr .                          # Build
#   docker build --target train -t spinexr:train .     # Training image only
#   docker build --target api -t spinexr:api .         # API image only
#
#   docker run --gpus all -v ./data:/app/data -v ./runs:/app/runs spinexr:train \
#       python scripts/train.py --prototype
#
#   docker run -p 8000:8000 -v ./runs:/app/runs spinexr:api
# =============================================================================

# ---------------------------------------------------------------------------
# Base: shared dependencies for all stages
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

# Default: run training
CMD ["python", "scripts/train.py", "--prototype"]

# ---------------------------------------------------------------------------
# API: lightweight image for inference serving
# ---------------------------------------------------------------------------
FROM base AS api

RUN pip install --no-cache-dir -e ".[api]"

COPY configs/ configs/
COPY scripts/ scripts/
COPY src/ src/

EXPOSE 8000

CMD ["uvicorn", "spinexr.inference.app:create_app", "--factory", \
     "--host", "0.0.0.0", "--port", "8000"]
