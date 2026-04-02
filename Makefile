.PHONY: setup venv lint test data train deploy clean help \
       docker-build docker-train docker-api docker-test

VENV_DIR = .venv
PYTHON = $(VENV_DIR)/Scripts/python
PIP = $(VENV_DIR)/Scripts/pip

# =============================================================================
# Help
# =============================================================================

help: ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

# =============================================================================
# Environment Setup
# =============================================================================

venv: ## Create virtual environment
	python -m venv $(VENV_DIR)
	$(PIP) install --upgrade pip
	@echo ""
	@echo "Virtual environment created at $(VENV_DIR)/"
	@echo "Activate it with:  source $(VENV_DIR)/Scripts/activate"

setup: venv ## Create venv + install all dependencies + pre-commit hooks
	$(PIP) install -e ".[dev,api,deploy]"
	$(VENV_DIR)/Scripts/pre-commit install
	@echo ""
	@echo "Setup complete! Activate venv:  source $(VENV_DIR)/Scripts/activate"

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

convert: ## Convert DICOM files to JPG with CLAHE
	$(PYTHON) scripts/convert_dicoms.py

labels: ## Generate YOLO labels from VinDr annotations
	$(PYTHON) scripts/prepare_labels.py

split: ## Split dataset into train/val
	$(PYTHON) scripts/split_dataset.py

validate: ## Validate processed dataset
	$(PYTHON) scripts/validate_data.py

data: organize convert labels split validate ## Run full data pipeline

# =============================================================================
# Training & Deploy
# =============================================================================

train: ## Train YOLOv8 model
	$(PYTHON) scripts/train.py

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
