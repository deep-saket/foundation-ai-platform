#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
MODEL_ID=mlx-community/diffusiongemma-26B-A4B-it-4bit
MODEL_DIR="$PROJECT_DIR/models/mlx-community--diffusiongemma-26B-A4B-it-4bit"

if ! command -v hf >/dev/null 2>&1; then
  echo "Missing Hugging Face CLI. Install huggingface_hub first." >&2
  exit 1
fi

mkdir -p "$MODEL_DIR"
hf download "$MODEL_ID" --local-dir "$MODEL_DIR"
echo "Model downloaded to $MODEL_DIR"

