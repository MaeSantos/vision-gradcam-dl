.PHONY: install train test lint format serve app docker-build clean

PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
RUFF ?= .venv/bin/ruff
UVICORN ?= .venv/bin/uvicorn
STREAMLIT ?= .venv/bin/streamlit

install:
	$(PYTHON) -m pip install -e ".[dev]"

train:
	$(PYTHON) -m vision_gradcam.cli train --epochs 12 --batch-size 128

test:
	$(PYTEST)

lint:
	$(RUFF) check src tests app

format:
	$(RUFF) format src tests app

serve:
	$(UVICORN) vision_gradcam.api:app --host 0.0.0.0 --port 8000 --reload

app:
	$(STREAMLIT) run app/streamlit_app.py

docker-build:
	docker build -t vision-gradcam-dl:latest .

clean:
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
