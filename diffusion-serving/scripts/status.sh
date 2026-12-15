#!/bin/sh
set -eu

if curl -fsS --max-time 5 http://127.0.0.1:8090/v1/models; then
  printf '\nDiffusionGemma is ready.\n'
  exit 0
fi
echo "DiffusionGemma is stopped or not ready."
exit 1

