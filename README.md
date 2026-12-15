# Foundation AI Platform

Configuration-driven LLM platform for registering, routing, and serving models
through a unified API. The control plane is a development-stage implementation:
its core registry and gateway paths are tested, while the CUDA container
orchestration and scale-to-zero paths still need production hardening. See the
[repository review](docs/REPOSITORY_REVIEW.md) for the verified status.

## Goals

- Python 3.12+
- Configuration-driven behavior through YAML and environment overrides
- Plugin-driven model family integration
- Fully testable without GPU access
- Stable interfaces between subsystems
- Documentation-first repository structure

## Repository Layout

- `llm_platform/`: core Python package
- `configs/`: YAML configuration examples and defaults
- `docs/`: architecture and operational design documents
- `tests/`: unit, integration, and end-to-end test suites
- `scripts/`: operator and developer scripts
- `deployment/`: deployment assets and environment templates
- `mac-serving/`: native Apple Silicon llama.cpp serving path and API contract
- `diffusion-serving/`: native Apple Silicon DiffusionGemma serving path,
  lifecycle tools, API contract, footprint plan, and benchmarks

## Quick Start

Install [uv](https://docs.astral.sh/uv/), then on a fresh development checkout:

```bash
make init
make check
LLM_PLATFORM__SERVING__IMPLEMENTATION=fake \
  uv run uvicorn llm_platform.gateway.app:create_default_app \
  --factory --host 127.0.0.1 --port 8000
```

`make init` applies Alembic migrations and seeds the sample catalog. Back up an
existing database before initialization; databases created before Alembic was
introduced may require a one-off migration. The review document records the
schema issue found in this checkout.

The gateway is keyless only when configured for loopback. Before exposing it on
another interface, set `LLM_PLATFORM_API_KEY`; authenticated requests use
`Authorization: Bearer <key>`. CORS origins are explicit in
`configs/platform.yaml`, and automatic cache registration/model prewarming are
disabled unless deliberately enabled.

For the native Gemma 4 E4B service on Apple Silicon, follow the
[Mac serving guide](mac-serving/README.md) and its
[API contract](mac-serving/docs/API_CONTRACT.md).

For `google/diffusiongemma-26B-A4B-it`, use the separate
[DiffusionGemma serving guide](diffusion-serving/README.md). It runs a pinned
4-bit MLX conversion on port 8090 without changing the Gemma 4 endpoint and
includes a [benchmark comparison](diffusion-serving/docs/BENCHMARK_COMPARISON.md).

## Delivery Phases

1. Phase 0: architecture, interfaces, schemas, configuration, tests, docs
2. Phase 1: registry skeleton
3. Phase 2: plugin framework skeleton
4. Phase 3: lifecycle management skeleton
5. Phase 4: routing skeleton
6. Phase 5: gateway skeleton
7. Phase 6: telemetry skeleton

## Current Status

This repository currently provides a working scaffold intended to evolve into
a production internal AI platform without locking the design to one model
family or serving engine.

It now also includes:

- a placement-aware local HuggingFace Transformers backend for `cpu`, `mps`, and `cuda`
- Alembic-managed SQLite persistence by default
- a smoke-test script for a real local model-hosting path
- a native Apple Silicon serving path in [`mac-serving`](mac-serving/README.md)
  for Gemma 4 E4B GGUF models using llama.cpp's Metal backend, with an
  OpenAI-compatible endpoint, lifecycle controls, health and metrics endpoints,
  footprint planning, and benchmarking tools
- a native Apple Silicon serving path in
  [`diffusion-serving`](diffusion-serving/README.md) for DiffusionGemma 26B A4B
  using MLX 4-bit weights, entropy-bound canvas decoding, an OpenAI-compatible
  chat endpoint, reproducible lifecycle controls, and measured Mac benchmarks
