.PHONY: bootstrap download plan doctor command start stop status benchmark test

PYTHON := .venv/bin/python

bootstrap:
	./scripts/bootstrap.sh

download:
	./scripts/download_model.sh

plan:
	$(PYTHON) -m diffusion_serving plan

doctor:
	$(PYTHON) -m diffusion_serving doctor

command:
	$(PYTHON) -m diffusion_serving command

start:
	./scripts/start.sh

stop:
	./scripts/stop.sh

status:
	./scripts/status.sh

benchmark:
	$(PYTHON) -m diffusion_serving benchmark --requests 3 --max-tokens 128

test:
	$(PYTHON) -m pytest

