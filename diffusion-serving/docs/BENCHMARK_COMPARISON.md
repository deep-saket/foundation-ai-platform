# DiffusionGemma versus Gemma 4 on this Mac

Benchmarks validated `2026-10-04`, with streaming TTFT and FLOPs analysis added
`2026-10-09`, on a 64 GiB Apple M4 Max. This document keeps local serving measurements separate
from Google's model-quality scores because the local Gemma endpoint is the
smaller `google/gemma-4-E4B` base model, while the official quality table
compares two 26B A4B instruction-tuned models.

## Local configuration

| Item | Gemma 4 E4B | DiffusionGemma 26B A4B |
|---|---|---|
| Runtime used for benchmark | llama.cpp 0.4.1, build 10964 | mlx-serve 26.10.1, MLX 0.32.3 |
| Artifact | GGUF Q8_0 | MLX 4-bit affine |
| Parameters relevant to compute | 4.5B effective; about 8B including embeddings | 3.8B active; 25.2B total |
| Weight storage | 7.47 GiB | 15.41 GiB |
| Deployed context | 4 slots × 16,384 | 1 request × 32,768 |
| API | `/v1/completions` | `/v1/chat/completions` |
| Generation | autoregressive, token-by-token | block diffusion, 256-token canvas |
| Port | 8080 | 8090 while running |

The DiffusionGemma footprint planner budgets 15.41 GiB of actual weights,
7.50 GiB for a worst-case 32K BF16 KV cache, 6 GiB of MLX workspace, 0.5 GiB
for the runtime, and 8 GiB for macOS: 37.41 GiB projected, leaving 26.59 GiB
of the Mac's 64 GiB as planned headroom. This is deliberately conservative;
live resident memory depends on prompt length and Metal allocation behavior.

## Local speed results

### Warm streaming latency and TTFT (2026-10-09)

This run measured one excluded warm-up followed by five requests per model,
with each server running alone. TTFT is wall time to the first non-empty SSE
content event; end-to-end latency runs through the terminal `[DONE]` event.

| Measurement | Gemma 4 E4B | DiffusionGemma |
|---|---:|---:|
| Completion tokens | 640 (128 each) | 541 (104–113 each) |
| Median TTFT | 0.053 s | 2.156 s |
| Mean TTFT | 0.053 s | 2.174 s |
| Median end-to-end latency | 2.336 s | 2.158 s |
| Mean end-to-end latency | 2.337 s | 2.176 s |
| Delivered HTTP throughput | 54.77 tok/s | 49.73 tok/s |

DiffusionGemma's first content appeared only about 2 ms before `[DONE]`: the
server completed adaptive canvas denoising before releasing content chunks in
a burst. Gemma instead surfaced its first autoregressive token after about 53
ms and continued streaming during generation. DiffusionGemma therefore had a
slightly lower median completion time in this sample, but Gemma provided a much
more responsive streaming experience and higher aggregate delivered throughput.

The measured DiffusionGemma requests used 9–14 denoising steps; their internal
decoder rates varied from 41.7 to 66.5 tok/s. This run and the older
non-streaming run below have different warm-state and output-length behavior.
Together they show that throughput ordering is workload-sensitive rather than
a universal property of either architecture.

### Earlier non-streaming run (2026-10-04)

Both runs used five sequential HTTP requests, the prompt `Explain unified
memory on Apple Silicon in one concise paragraph.`, temperature 0, and a
128-token output ceiling. DiffusionGemma stopped naturally between 106 and 110
tokens; the base Gemma completion filled all 128 tokens.

| Measurement | Gemma 4 E4B | DiffusionGemma | Difference |
|---|---:|---:|---:|
| Delivered completion tokens | 640 | 536 | content-dependent |
| Total wall time | 13.103 s | 9.114 s | DiffusionGemma 30.4% lower |
| Delivered throughput | 48.84 tok/s | 58.81 tok/s | DiffusionGemma 20.4% higher |
| Mean request latency | 2.621 s | 1.823 s | DiffusionGemma 30.4% lower |
| Median request latency | 2.088 s | 1.674 s | DiffusionGemma 19.8% lower |
| Observed request range | not emitted by existing tool | 1.504–2.294 s | — |

The DiffusionGemma server log reported 10–14 denoising steps out of the 48-step
maximum, 9.1–12.8 committed tokens per forward pass, and individual decode
rates from 47.3 to 72.8 tok/s. A separate 64-token streaming request used seven
steps and reported 91.3 decode tok/s. This variability is expected: adaptive
stopping spends less compute on an easier canvas.

## Estimated compute work (FLOPs)

A model does not have one fixed FLOPs number: FLOPs are the arithmetic required
for a particular prompt, output length, batch, and sampling path. The estimates
below use the common inference approximation

```text
dense-equivalent FLOPs = 2 × active parameters × token positions forwarded
```

where a multiply-accumulate counts as two floating-point operations. Google's
4.5B *effective* figure is used for Gemma 4 E4B because its additional
per-layer embedding tables are lookups rather than full matrix multiplies.
DiffusionGemma activates 3.8B of its 25.2B parameters on each forward pass.

| Compute estimate | Gemma 4 E4B | DiffusionGemma 26B A4B |
|---|---:|---:|
| One model pass over one position | ~9.0 GFLOP-equivalent | ~7.6 GFLOP-equivalent |
| Passes per generated position | 1 | 10–14 measured; 11 mean |
| Work per canvas/output position | ~9.0 GFLOP-equivalent | ~76.0–106.4 GFLOP-equivalent; 83.6 mean |
| One 128-position generation | ~1.152 TFLOP-equivalent | ~9.728–13.619 TFLOP-equivalent; 10.701 mean |
| Maximum 48-step, 128-position canvas | not applicable | ~46.694 TFLOP-equivalent |

For the exact five-request run, the Gemma decoder produced 640 tokens for an
estimated `640 × 9.0 = 5.760` TFLOP-equivalent. DiffusionGemma forwarded five
128-position canvases for a total of 55 denoising steps, yielding
`2 × 3.8B × 128 × 55 = 53.504` TFLOP-equivalent. It therefore performed about
9.29 times as much estimated decoder work across the benchmark, or about 99.82
GFLOP-equivalent per delivered token because 536 tokens survived EOS trimming.
That is 11.09 times Gemma's estimated work per delivered token.

Dividing those estimates by measured wall time gives about 0.440
TFLOP-equivalent/s for Gemma and 5.871 TFLOP-equivalent/s for DiffusionGemma.
These are not the M4 Max's physical FLOP/s. They show that canvas batching keeps
the GPU much more computationally occupied: DiffusionGemma completed more
estimated arithmetic in less wall time by processing many positions in
parallel. Gemma's one-token autoregressive decode is instead dominated by
repeatedly reading weights from unified memory.

Treat these as architecture-level comparisons, not profiler measurements:

- Q8_0 and 4-bit affine kernels execute packed quantized operations plus
  dequantization, so conventional floating-point FLOPs do not exactly describe
  the hardware instructions.
- The approximation omits prompt prefill, attention-score work, normalization,
  activation functions, routing, vocabulary softmax, sampling, and KV-cache
  traffic. The implied rates are conservative because wall time includes some
  omitted work.
- Diffusion work changes with adaptive denoising. At the full 48-step limit it
  would reach 364.8 GFLOP-equivalent per canvas position, about 40.5 times the
  Gemma estimate, but the measured requests stopped after 10–14 steps.
- FLOPs alone do not predict latency on Apple Silicon; memory bandwidth,
  quantization, kernel shape, and parallel occupancy are decisive.

The established Gemma 4 baseline from the earlier isolated run remains 60.07
HTTP tok/s and 63.23 native tok/s for a 128-token generation. A live 16-token
sample after this comparison reported 60.52 decode tok/s. The five-request
48.84 tok/s result above includes full HTTP wall time and an initial slow
request after unloading the larger model, so it should not replace that steady
state baseline.

After measurement, Homebrew llama.cpp was upgraded to 0.5.0 and the final
Gemma 4 service was restarted under that runtime. The table intentionally names
0.4.1 because changing the recorded benchmark runtime retroactively would make
the result unreproducible.

Reproduce the local measurements:

```bash
cd diffusion-serving
make start
.venv/bin/diffusion-serve benchmark \
  --requests 5 --max-tokens 128 \
  --prompt 'Explain unified memory on Apple Silicon in one concise paragraph.'
make stop

cd ../mac-serving
.venv/bin/mac-serve benchmark \
  --requests 5 --concurrency 1 --max-tokens 128 \
  --prompt 'Explain unified memory on Apple Silicon in one concise paragraph.'
```

## Official like-for-like quality comparison

Google's model card compares DiffusionGemma 26B A4B IT with Gemma 4 26B A4B
IT using the recommended entropy-bound sampler. Selected published scores are:

| Benchmark | DiffusionGemma 26B A4B | Gemma 4 26B A4B |
|---|---:|---:|
| MMLU Pro | 77.6% | 82.6% |
| AIME 2026, no tools | 69.1% | 88.3% |
| LiveCodeBench v6 | 69.1% | 77.1% |
| GPQA Diamond | 73.2% | 82.3% |
| HLE, no tools | 11.0% | 8.7% |
| MMMU Pro | 54.3% | 73.8% |
| MRCR v2, 8-needle 128K average | 32.0% | 44.1% |

Gemma 4 leads most of the published quality tasks; DiffusionGemma's trade is
parallel denoising and adaptive inference rather than a blanket quality win.
Google also reports over 1,100 tok/s on an H100 in FP8, which is a datacenter
accelerator result and must not be applied to this 4-bit M4 Max deployment.

Sources: [Google's Gemma 4 E4B model card](https://huggingface.co/google/gemma-4-E4B),
[Google's DiffusionGemma model card](https://huggingface.co/google/diffusiongemma-26B-A4B-it),
[MLX conversion](https://huggingface.co/mlx-community/diffusiongemma-26B-A4B-it-4bit),
and [mlx-serve runtime](https://github.com/ddalcu/mlx-serve).

## Interpretation and limits

- The local speed comparison is a system-level observation, not a controlled
  model-quality comparison: instruction tuning, quantization, prompt template,
  parameter count, and stopping behavior differ.
- DiffusionGemma is single-request on this runtime. Its strength is low-batch
  latency; it does not offer the Gemma service's four continuous-batching slots.
- Only text chat was exercised. The checkpoint is multimodal, but this runtime's
  discovery response advertised text input for the tested deployment, so vision
  remains outside the local API contract.
- Generation is stochastic at the canvas level even with request temperature 0;
  measure distributions over several runs rather than treating one run as a
  guaranteed service level.
