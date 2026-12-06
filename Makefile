IMAGE ?= voiceguard:latest

.PHONY: run build test lint local-test serve
# One command: build the image and run it end to end.
run: build
	docker run --rm $(IMAGE)

build:
	docker build --target runtime -t $(IMAGE) .

test:
	docker build --target test -t voiceguard:test .
	docker run --rm voiceguard:test

# Without Docker (needs a venv with requirements-dev.txt installed):
local-test:
	python -m pytest

lint:
	ruff check . && ruff format --check . && mypy

serve:
	PYTHONPATH=src python -m uvicorn --factory voiceguard.api.app:create_app --port 8000
