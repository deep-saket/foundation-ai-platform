# Foundation DiffusionGemma Serving

Mac-native serving for `google/diffusiongemma-26B-A4B-it` on this 64 GiB M4 Max.
The service uses the 4-bit MLX conversion from `mlx-community` and the native
`mlx-serve` runtime. It exposes an OpenAI-compatible chat API on loopback port
`8090` and leaves the Gemma 4 endpoint on `127.0.0.1:8080` unchanged.

## Why this runtime

DiffusionGemma is not an autoregressive llama.cpp model. It generates a
256-token canvas through iterative denoising, so standard `llama-server`,
Ollama, and MLX-LM cannot serve it correctly. The pinned runtime implements the
reference 48-step entropy-bound sampler, 0.8 to 0.4 temperature schedule,
self-conditioning, and adaptive early stopping, while retaining a persistent
model and an OpenAI-compatible HTTP API.

The artifact is a quantized conversion of the exact Google checkpoint. Its four
weight shards total about 15.4 GiB, versus about 47 GiB for BF16. The checked-in
32K context profile budgets approximately 0.23 GiB for the text KV cache, 6 GiB
for MLX graphs/workspaces, 0.5 GiB for the runtime, and 8 GiB for macOS. Run
`make plan` after download to replace the estimated weight size with the actual
files on disk.

## Install and operate

```bash
cd diffusion-serving
make bootstrap
make download
make doctor
make plan
make start
```

The bootstrap pins and verifies `mlx-serve` 26.10.1 rather than depending on a
mutable system install. The model download is resumable.

```bash
curl http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "diffusiongemma-26B-A4B-it",
    "messages": [{"role": "user", "content": "Why is the sky blue?"}],
    "max_tokens": 128,
    "temperature": 0
  }'
```

Operational commands:

- `make status` checks model discovery and readiness.
- `make benchmark` runs three sequential 128-token chat requests.
- `make stop` sends a graceful termination only to the PID owned by this folder.
- `make test` validates configuration, command construction, and footprint math.

The bind is intentionally restricted to loopback. Other projects on this Mac
can use `http://127.0.0.1:8090/v1`; LAN exposure and authentication are outside
this profile. See `docs/API_CONTRACT.md` for the client contract and
`docs/BENCHMARK_COMPARISON.md` for measured results and caveats.

