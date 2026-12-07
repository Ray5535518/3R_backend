.PHONY: install prepare-data train-model format lint test-pytest run-api clean

PYTHON ?= python

install:
	$(PYTHON) -m pip install -e ".[dev]"

prepare-data:
	$(PYTHON) scripts/prepare_data.py

train-model:
	$(PYTHON) scripts/train_model.py

format:
	isort --profile black .
	black .

lint:
	isort --profile black --check .
	black --check .
	flake8
	pylint src

test-pytest:
	pytest --cov=src/example --cov-report=term-missing --cov-fail-under=60

run-api:
	uvicorn example.api:app --host 0.0.0.0 --port 8000

clean:
	rm -rf build dist .pytest_cache .coverage htmlcov src/*.egg-info
