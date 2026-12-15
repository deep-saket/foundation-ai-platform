UV ?= uv

.PHONY: init test lint check

init:
	$(UV) sync --extra dev
	$(UV) run python scripts/bootstrap.py

test:
	$(UV) run --extra dev pytest

lint:
	$(UV) run --extra dev ruff check llm_platform scripts tests alembic mac-serving/src mac-serving/tests diffusion-serving/src diffusion-serving/tests
	$(UV) run --extra dev mypy llm_platform mac-serving/src diffusion-serving/src

check: lint test
