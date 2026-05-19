.PHONY: setup venv lint test data preflight sanity eval clean clean-venv reset help \
       train train-list train-baseline train-yolo11s-p2 train-rt-detr \
       docker-build docker-train docker-api docker-test \
       deploy-staging deploy-prod serve-local smoke-test index-training-staging index-training-prod

VENV_DIR = .venv
PYTHON = $(VENV_DIR)/bin/python
PIP = $(VENV_DIR)/bin/pip

# =============================================================================
# Help
# =============================================================================

help: ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

# =============================================================================
# Environment Setup
# =============================================================================

venv: ## Create virtual environment
	python3.11 -m venv $(VENV_DIR)
	$(PYTHON) -m pip install --upgrade pip
	@echo ""
	@echo "Virtual environment created at $(VENV_DIR)/"
	@echo "Activate it with:  source $(VENV_DIR)/bin/activate"

setup: venv ## Create venv + install all dependencies
	$(PIP) install -e ".[dev,api,deploy]"
	@echo ""
	@echo "Setup complete! Activate venv:  source $(VENV_DIR)/bin/activate"

# =============================================================================
# Code Quality
# =============================================================================

lint: ## Run linter and formatter
	$(PYTHON) -m ruff check src/ scripts/ tests/ --fix
	$(PYTHON) -m ruff format src/ scripts/ tests/

test: ## Run tests
	$(PYTHON) -m pytest tests/ -v

# =============================================================================
# Data Pipeline
# =============================================================================

organize: ## Move raw data into data/raw/ structure
	$(PYTHON) scripts/organize_raw_data.py

verify: ## Verify SHA256 checksums of data/raw/ against SHA256SUMS.txt
	$(PYTHON) scripts/verify_checksums.py --workers 8

convert: ## Convert DICOM files to JPG with CLAHE
	$(PYTHON) scripts/convert_dicoms.py --workers 8

labels: ## Generate YOLO labels from VinDr annotations
	$(PYTHON) scripts/prepare_labels.py

split: ## Split dataset into train/val
	$(PYTHON) scripts/split_dataset.py

validate: ## Validate processed dataset
	$(PYTHON) scripts/validate_data.py

data: organize verify convert labels split validate ## Run full data pipeline

# =============================================================================
# Training — three pipelines on the IDENTICAL train/val split (seed=42,
# study-level stratified — set in src/spinexr/constants.py:RANDOM_SEED).
# Sparse R-CNN is the published baseline (MICCAI 2021, mAP@0.5 = 33.15%);
# YOLO11s+P2 and RT-DETR-l are challengers reported as Δ vs that baseline.
# =============================================================================

train-list: ## List the three training pipelines and how to invoke each
	@echo ""
	@echo "Training pipelines (identical data split, seed=42):"
	@echo ""
	@echo "  make train-baseline      — Sparse R-CNN  (BASELINE, MICCAI 2021 33.15%)"
	@echo "  make train-yolo11s-p2    — YOLO11s + P2  (challenger: small-object head)"
	@echo "  make train-rt-detr       — RT-DETR-l     (challenger: global attention)"
	@echo ""
	@echo "Each target prints config path, output dir, git commit, and date"
	@echo "to its own banner so runs/<name>/ is unambiguously attributable."
	@echo ""

train: ## (removed) Pick a specific pipeline — see `make train-list`
	@echo ""
	@echo "❌ 'make train' is intentionally removed. Pick a specific pipeline:"
	@echo ""
	@echo "  make train-baseline      — Sparse R-CNN  (BASELINE)"
	@echo "  make train-yolo11s-p2    — YOLO11s + P2  (challenger)"
	@echo "  make train-rt-detr       — RT-DETR-l     (challenger)"
	@echo ""
	@echo "Or:  make train-list"
	@exit 1

# --- Banner: prints which pipeline is about to run, with audit metadata.
# $(1) = pipeline label, $(2) = config path, $(3) = output dir
# Each line is its own shell so we use @ on every one. $$(...) escapes Make.
define _print_banner
	@echo ""
	@echo "═══════════════════════════════════════════════════════════════════════"
	@echo "  Pipeline: $(1)"
	@echo "  Config:   $(2)"
	@echo "  Output:   $(3)"
	@echo "  Commit:   $$(git rev-parse --short HEAD 2>/dev/null || echo untracked)"
	@echo "  Date:     $$(date -Iseconds 2>/dev/null || date)"
	@echo "  Split:    data/splits/{train,val,test}.txt  (seed=42, study-level)"
	@echo "═══════════════════════════════════════════════════════════════════════"
	@echo ""
endef

train-baseline: ## Train Sparse R-CNN baseline (MICCAI 2021, mAP@0.5=33.15%) — requires MMDetection
	$(call _print_banner,Sparse R-CNN (BASELINE — MICCAI 2021),configs/train_sparse_rcnn.yaml,runs/spinexr_sparse_rcnn/)
	@$(PYTHON) -c "import mmdet" 2>/dev/null || { \
	    echo "❌ Sparse R-CNN requires MMDetection. Install:  pip install mmdet>=3.3.0"; \
	    echo "   Then integrate the mmdet runner — see configs/train_sparse_rcnn.yaml header."; \
	    exit 1; \
	}
	@echo "❌ MMDetection runner not yet wired into scripts/train.py (the YOLO/RTDETR"
	@echo "   dispatcher in src/spinexr/training/train.py:_select_model_class needs"
	@echo "   a third branch for framework: mmdet). Until then, the config is the"
	@echo "   specification — not runnable. See configs/train_sparse_rcnn.yaml."
	@exit 1

train-yolo11s-p2: ## Train YOLO11s + P2 head challenger (small-object optimized)
	$(call _print_banner,YOLO11s + P2 head (CHALLENGER),configs/train_yolo11s_p2.yaml,runs/spinexr_yolo11s_p2/)
	$(PYTHON) scripts/train.py --config configs/train_yolo11s_p2.yaml

train-rt-detr: ## Train RT-DETR-l challenger (transformer, global attention)
	$(call _print_banner,RT-DETR-l (CHALLENGER),configs/train_rt_detr.yaml,runs/spinexr_rt_detr_l/)
	$(PYTHON) scripts/train.py --config configs/train_rt_detr.yaml

preflight: ## Automated config + GPU smoke checks (CPU tests always run, GPU tests auto-skip)
	$(PYTHON) -m pytest tests/test_pipeline_preflight.py -v

sanity: ## Overfit-1-batch sanity test (run BEFORE every multi-hour training)
	$(PYTHON) scripts/sanity_overfit.py

eval: ## Evaluate trained weights — REQUIRES WEIGHTS=path/to/best.pt (override SPLIT=test for test split)
	@if [ -z "$(WEIGHTS)" ]; then \
		echo "❌ WEIGHTS= is required. Example:"; \
		echo "   make eval WEIGHTS=runs/spinexr_yolo11s_p2/weights/best.pt"; \
		echo "   make eval WEIGHTS=runs/spinexr_rt_detr_l/weights/best.pt SPLIT=test"; \
		exit 2; \
	fi
	$(PYTHON) scripts/evaluate.py --split $(or $(SPLIT),val) --weights $(WEIGHTS)

# =============================================================================
# Modal deployment — staging vs production (AI-13)
# MODAL_ENV selects which app+secret suffix to use; both `app.py` and
# `indexer.py` read it. Default (no env set) is staging — safer than prod.
# =============================================================================

deploy-staging: ## Deploy inference + indexer to spinexr-*-staging Modal apps
	MODAL_ENV=staging $(PYTHON) -m modal deploy src/modal_app/app.py
	MODAL_ENV=staging $(PYTHON) -m modal deploy src/modal_app/indexer.py

deploy-prod: ## Deploy inference + indexer to spinexr-*-prod Modal apps
	@printf "Deploying to PROD. Continue? [y/N] " && read ans && [ "$$ans" = "y" ]
	MODAL_ENV=prod $(PYTHON) -m modal deploy src/modal_app/app.py
	MODAL_ENV=prod $(PYTHON) -m modal deploy src/modal_app/indexer.py

serve-local: ## Dev mode — modal serve with hot reload (uses staging secrets/volume)
	MODAL_ENV=staging $(PYTHON) -m modal serve src/modal_app/app.py

smoke-test: ## POST a sample request to the deployed Modal endpoint; verify status=ok
	@if [ -z "$(URL)" ] || [ -z "$(TOKEN)" ] || [ -z "$(S3_KEY)" ]; then \
		echo "Usage:  make smoke-test URL=https://...predict.modal.run TOKEN=<bearer> S3_KEY=<path>"; \
		exit 1; \
	fi
	$(PYTHON) scripts/smoke_test.py --endpoint-url $(URL) --token $(TOKEN) --s3-key $(S3_KEY)

index-training-staging: ## Index training set into the staging Pinecone index
	MODAL_ENV=staging $(PYTHON) scripts/index_training_set.py

index-training-prod: ## Index training set into the prod Pinecone index
	@printf "Re-index PROD Pinecone. Continue? [y/N] " && read ans && [ "$$ans" = "y" ]
	MODAL_ENV=prod $(PYTHON) scripts/index_training_set.py

# =============================================================================
# Docker
# =============================================================================

docker-build: ## Build Docker images (train + api)
	docker compose build

docker-train: ## Run training in Docker (GPU required)
	docker compose run --rm train

docker-api: ## Start inference API in Docker
	docker compose up api

docker-test: ## Run tests in Docker
	docker compose run --rm test

# =============================================================================
# Cleanup
# =============================================================================

clean: ## Remove ALL derived data (keeps raw). Forces `make data` to rebuild splits + interim from scratch.
	rm -rf data/interim data/splits runs

clean-venv: ## Remove .venv (chain with setup: make clean-venv setup)
	rm -rf $(VENV_DIR)

reset: clean clean-venv ## Full wipe: venv + interim + splits + runs (keeps raw)
