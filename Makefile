.PHONY: setup venv lint test data train preflight sanity eval deploy clean clean-venv reset help \
       docker-build docker-train docker-api docker-test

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

setup: venv ## Create venv + install all dependencies + pre-commit hooks
	$(PIP) install -e ".[dev,api,deploy]"
	$(VENV_DIR)/bin/pre-commit install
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
# Training & Deploy
# =============================================================================

train: ## Train YOLOv8 model
	$(PYTHON) scripts/train.py

preflight: ## Automated config + GPU smoke checks (CPU tests always run, GPU tests auto-skip)
	$(PYTHON) -m pytest tests/test_pipeline_preflight.py -v

sanity: ## Overfit-1-batch sanity test (run BEFORE every multi-hour training)
	$(PYTHON) scripts/sanity_overfit.py

eval: ## Evaluate trained model on val (override SPLIT=test for the official test set)
	$(PYTHON) scripts/evaluate.py --split $(or $(SPLIT),val)

deploy: ## Deploy to Modal.com
	$(PYTHON) scripts/deploy.py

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

clean: ## Remove interim and processed data (keeps raw)
	rm -rf data/interim data/processed runs

clean-venv: ## Remove .venv (chain with setup: make clean-venv setup)
	rm -rf $(VENV_DIR)

reset: clean clean-venv ## Full wipe: venv + interim + processed + runs (keeps raw)
