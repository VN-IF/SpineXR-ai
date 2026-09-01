.PHONY: setup venv lint test data preflight sanity eval clean clean-venv reset help \
       exp eval report leaderboard \
       docker-build docker-train docker-test \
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
	$(PIP) install -e ".[dev,deploy]"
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

exp: ## Run an experiment — REQUIRES CONFIG=configs/experiments/E00x.yaml
	@if [ -z "$(CONFIG)" ]; then \
		echo "❌ CONFIG= is required. Available experiments:"; \
		ls -1 configs/experiments/*.yaml | sed "s/^/   /"; \
		echo ""; \
		echo "   make exp CONFIG=configs/experiments/E001_yolo11s_p2_baseline.yaml"; \
		exit 2; \
	fi
	$(PYTHON) scripts/experiment.py run --config $(CONFIG)

eval: ## Evaluate a finished run — REQUIRES RUN=<run_id> (override SPLIT=test)
	@if [ -z "$(RUN)" ]; then \
		echo "❌ RUN= is required. Finished runs:"; \
		ls -1t experiments/runs 2>/dev/null | head -10 | sed "s/^/   /"; \
		exit 2; \
	fi
	$(PYTHON) scripts/experiment.py eval --run $(RUN) --split $(or $(SPLIT),val)

report: ## Regenerate a run's charts + REPORT.md — REQUIRES RUN=<run_id>
	@if [ -z "$(RUN)" ]; then \
		echo "❌ RUN= is required. Finished runs:"; \
		ls -1t experiments/runs 2>/dev/null | head -10 | sed "s/^/   /"; \
		exit 2; \
	fi
	$(PYTHON) scripts/experiment.py report --run $(RUN)

leaderboard: ## Regenerate experiments/LEADERBOARD.md from every run's manifest
	$(PYTHON) scripts/experiment.py leaderboard

preflight: ## Automated config + GPU smoke checks (CPU tests always run, GPU tests auto-skip)
	$(PYTHON) -m pytest tests/test_pipeline_preflight.py -v

sanity: ## Overfit-1-batch sanity test (run BEFORE every multi-hour training)
	$(PYTHON) scripts/sanity_overfit.py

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

docker-test: ## Run tests in Docker
	docker compose run --rm test

# =============================================================================
# Cleanup
# =============================================================================

clean: ## Remove ALL derived data (keeps raw). Forces `make data` to rebuild splits + interim from scratch.
	rm -rf data/interim data/splits experiments/runs

clean-venv: ## Remove .venv (chain with setup: make clean-venv setup)
	rm -rf $(VENV_DIR)

reset: clean clean-venv ## Full wipe: venv + interim + splits + runs (keeps raw)
