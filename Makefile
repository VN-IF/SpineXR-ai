.PHONY: setup lint test data train clean help

help: ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

setup: ## Install dependencies and pre-commit hooks
	pip install -e ".[dev,api,deploy]"
	pre-commit install

lint: ## Run linter and formatter
	ruff check src/ scripts/ tests/ --fix
	ruff format src/ scripts/ tests/

test: ## Run tests
	pytest tests/ -v

organize: ## Move raw data into data/raw/ structure
	python scripts/organize_raw_data.py

convert: ## Convert DICOM files to JPG with CLAHE
	python scripts/convert_dicoms.py

labels: ## Generate YOLO labels from VinDr annotations
	python scripts/prepare_labels.py

split: ## Split dataset into train/val
	python scripts/split_dataset.py

validate: ## Validate processed dataset
	python scripts/validate_data.py

data: organize convert labels split validate ## Run full data pipeline

train: ## Train YOLOv8 model
	python scripts/train.py

deploy: ## Deploy to Modal.com
	python scripts/deploy.py

clean: ## Remove interim and processed data (keeps raw)
	rm -rf data/interim data/processed runs
