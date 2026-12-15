# `gateway/` — HTTP API Gateway

FastAPI-based HTTP gateway exposing the platform's model management, chat completion, health, and metrics endpoints. Supports both a native platform API and an OpenAI-compatible `/v1/` prefix.

---

## Files & Classes

### `speech.py` — Audio Routes

`POST /v1/audio/vad` returns voiced intervals. `POST /v1/audio/transcriptions`
returns an ASR transcript. Both accept an inline PCM WAV and an optional
deployment ID. See the [speech API and deployment guide](../../deployment/DGX_SPEECH.md).

### `app.py` — Application Factory

| Function | Signature | Use Case |
|---|---|---|
| `create_app` | `(platform_application: PlatformApplication) → FastAPI` | Creates a FastAPI app, pins the `PlatformApplication` container into `app.state`, and mounts all routers. |
| `create_default_app` | `() → FastAPI` | Convenience factory that builds the default app from `configs/platform.yaml`. Suitable for `uvicorn` entrypoints. |

---

### `dependencies.py` — Dependency Injection Helpers

FastAPI `Depends()` functions that retrieve services from the application state.

| Function | Signature | Use Case |
|---|---|---|
| `get_application` | `(request: Request) → PlatformApplication` | Retrieves the `PlatformApplication` container from `request.app.state`. Used by all route handlers to access services without re-initialization. |
| `get_chat_service` | `(request: Request, app_state: PlatformApplication) → ChatService` | Constructs a `ChatService` instance with a `VllmModelServer` using the current configuration. Used for the async chat completion endpoint. |

---

### `routes.py` — Route Definitions

Defines two routers: `router` (root prefix) and `v1_router` (`/v1` prefix for OpenAI compatibility).

#### Internal Helper

| Function | Signature | Use Case |
|---|---|---|
| `_translate_error` | `(error: PlatformError) → HTTPException` | Maps platform exceptions (`NotFoundError`, `RoutingError`, `ValidationError`) to appropriate HTTP status codes (404, 400, 500). |

#### Chat Completion Endpoints

| Endpoint | Method | Route | Response Model | Description |
|---|---|---|---|---|
| `create_chat_completion` | POST | `/chat/completions` | `ChatCompletionResponse` | Native platform chat completion with routing metadata. |
| `create_openai_chat_completion` | POST | `/v1/chat/completions` | `OpenAIChatCompletionResponse` | OpenAI-compatible chat completion that wraps the response in `choices[]` format. |

#### Model Management Endpoints

| Endpoint | Method | Route | Response Model | Description |
|---|---|---|---|---|
| `register_model` | POST | `/models/register` | `ModelResponse` (201) | Register a new model in the platform registry. |
| `deploy_model` | POST | `/models/deploy` | `DeploymentResponse` (201) | Deploy a registered model through the configured serving backend. |
| `unload_model` | POST | `/models/unload` | `DeploymentResponse` | Unload an active deployment. |
| `validate_model` | POST | `/models/validate` | `ValidationResponse` | Inspect a HuggingFace repo and return a compatibility report. |
| `list_models` | GET | `/models` | `ModelsResponse` | List all registered models. |
| `get_model` | GET | `/models/{model_id}` | `ModelResponse` | Get a single model by ID. |
| `get_model_status_v1` | GET | `/v1/models/{model_id}/status` | `ModelResponse` | Model status endpoint (v1 alias). |

#### Health & Metrics Endpoints

| Endpoint | Method | Route | Description |
|---|---|---|---|
| `get_health` | GET | `/health` | Returns serving backend health and aggregate telemetry metrics. |
| `get_metrics` | GET | `/metrics` | Returns telemetry snapshot (total requests, errors, average latency). |

> **Note:** All model management and chat endpoints are also mirrored under the `/v1/` prefix for OpenAI-compatible tooling.

### Runtime metadata

`GET /v1/deployments/{deployment_id}/runtime-metadata` requires the configured
gateway bearer credential and returns `503` if gateway authentication is not
configured. It is deliberately separate from registry capabilities. Results
are not cacheable and must not be substituted with repo or UI defaults.

The current LFM worker attests to the public system preset only when the
exact loaded string matches an allowlisted preset for that operation. Custom
prompts are never transported, even to authenticated callers. Safe numeric
settings are taken from the same generation constants or loaded config used
by inference. `unverified` means no public preset was attested; safe defaults
may still be available independently. Missing, old, or unreachable workers
and unsupported backend operations report unverified rather than guessing.
No model request is sent. Additional workers should define a narrow typed
protocol for their own public presets and safe settings instead of returning
raw configuration.

#### LFM spoken replies: session prompt and user text

In runtime metadata, the selected deployment must advertise
`operations.spoken_reply.supports_custom_system_prompt` and `supports_text_input`.
Both are false for older or unsupported workers. An authenticated realtime
session on a worker advertising the controls takes optional `system_prompt`
on `start` (nonblank text up to 2,048 characters). The worker uses that exact
system message in place of its loaded default. Omit the entire field for the
default; `ready.system_prompt_source` distinguishes `session` from
`worker_default` without echoing user content. A custom prompt can steer the
model away from audio; the gateway does not rewrite it to repair modality.

Send zero or more PCM16LE audio frames and at most one `{"type":"text","text":"…"}`
event (nonblank, up to 2,048 characters), then `end_input`. At least one of
audio (minimum 250 ms) and text is required. If both are present the model
receives audio then typed text in the same user message. Output is native
model audio; there is no browser transcript or generated text event. The
pinned interleaved generation API does not provide verified role-aligned
answer text separately from other tokens.
