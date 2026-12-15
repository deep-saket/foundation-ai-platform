# DiffusionGemma Local API Contract

Contract version: `1.0.0`  
Service version: `0.1.0`  
Validated: `2026-10-04`  
Base URL: `http://127.0.0.1:8090`  
Model: `diffusiongemma-26B-A4B-it`

## Scope

- `POST /v1/chat/completions` is the supported inference operation.
- `GET /v1/models` is the readiness and discovery operation.
- The service is loopback-only and has no authentication. Only processes on this
  Mac can connect under the checked-in configuration.
- Text requests are validated by this deployment. The model and runtime support
  vision, but image payloads are not part of this contract until separately
  exercised and benchmarked.
- The configured context ceiling is 32,768 tokens. Prompt, history, thinking,
  and generated output all consume that budget.
- Streaming commits blocks rather than individual autoregressive tokens. Clients
  must not assume one token per event or use event cadence as a token clock.

## Chat completion

```http
POST /v1/chat/completions HTTP/1.1
Host: 127.0.0.1:8090
Content-Type: application/json
```

```json
{
  "model": "diffusiongemma-26B-A4B-it",
  "messages": [
    {"role": "system", "content": "Answer concisely."},
    {"role": "user", "content": "Why is unified memory useful?"}
  ],
  "max_tokens": 128,
  "temperature": 0,
  "stream": false
}
```

| Field | Type | Required | Contract |
|---|---|---:|---|
| `model` | string | yes | Use `diffusiongemma-26B-A4B-it`. |
| `messages` | array | yes | Ordered `system`, `user`, and `assistant` turns. |
| `max_tokens` | integer | recommended | Maximum new tokens; default is 512 for this service. |
| `temperature` | number | no | `0` requests deterministic token selection; diffusion still initializes a canvas. |
| `stream` | boolean | no | Returns SSE block commits when true. |
| `stop` | string or array | no | Optional text stop sequence(s). |
| `tools` | array | no | OpenAI tool definitions; supported by the runtime but not benchmarked here. |

Successful non-streaming responses use the OpenAI chat shape. This example is
from the validated live deployment:

```json
{
  "id": "chatcmpl-1791091069405",
  "object": "chat.completion",
  "model": "diffusiongemma-26B-A4B-it",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Unified Memory on Apple Silicon is a high-performance architecture where the CPU, GPU, and neural engine all share a single pool of low-latency, high-bandwidth memory."
      },
      "finish_reason": "length"
    }
  ],
  "usage": {
    "prompt_tokens": 20,
    "completion_tokens": 64,
    "total_tokens": 84
  }
}
```

Consumers must tolerate additional fields. IDs, timestamps, token counts, and
content vary per request.

## Streaming

With `"stream": true`, the response is `text/event-stream`. Parse each `data:`
line as JSON, append `choices[0].delta.content` when present, and stop at
`data: [DONE]`. The validated runtime emits token-shaped SSE chunks after a
canvas commits; those chunks can arrive in a burst. Event cadence is therefore
not time-to-token and must not be used as a token clock.

## Model discovery and errors

`GET /v1/models` returns `200` only after the runtime is accepting requests.
The OpenAI-compatible model list is in `data`. The discovery ID is the local
artifact directory name, `mlx-community--diffusiongemma-26B-A4B-it-4bit`; use
the stable contract alias `diffusiongemma-26B-A4B-it` in generation requests.

The validated discovery record reports:

- state `ready`, architecture `diffusion_gemma`, and engine `mlx`;
- 4-bit quantization, 30 layers, hidden size 2,816, and vocabulary 262,144;
- 32,768-token deployed context;
- `chat`, `tool_use`, `streaming`, `reasoning`, and `json_schema` capabilities;
- single-request scheduling with batched decode disabled for this architecture.

| Condition | Status | Handling |
|---|---:|---|
| Malformed JSON or request | `400` | Correct the request; do not retry unchanged. |
| Unknown route | `404` | Treat as client/configuration error. |
| Model loading or unavailable | `5xx` | Retry with bounded exponential backoff. |
| Client disconnect | varies | The server cancels at a denoising-step boundary. |

Set client timeouts to at least 600 seconds for cold model load or long outputs.
Do not retry generation blindly: a timed-out request may have already consumed
substantial local GPU time.
