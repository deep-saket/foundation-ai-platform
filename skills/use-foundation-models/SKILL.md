---
name: use-foundation-models
description: Discover and call models on a Foundation AI Platform gateway. Use when integrating an application or agent with capability-routed chat, multimodal prompts, clip or streaming speech recognition, voice activity detection, turn detection, speech synthesis, or speech-to-speech. Not for installing or operating model workers.
---

# Use Foundation Models

Use the platform's public gateway, not individual worker endpoints. This guide works as a standalone Markdown reference; the calling application only needs HTTP and, for realtime speech, WebSocket access.

## Connect and discover

1. Read the operator-provided gateway **origin** (no trailing `/v1`) from a setting such as `FOUNDATION_GATEWAY_URL`. For a Mac with an existing DGX SSH tunnel, it can be `http://127.0.0.1:18000`. This address will not work from another machine or container unless the gateway is reachable from that process. Use HTTPS/WSS off loopback; do not expose private worker ports or set up access without authorization.
2. Read `LLM_PLATFORM_API_KEY` from the application's secret store if authentication is enabled. Send `Authorization: Bearer <key>` with HTTP requests, and pass `api_key` in the first WebSocket message. Do not put secrets in URLs, logs, source, or browser bundles.
3. Check `GET /health`, then `GET /v1/console/overview?limit=1`. Join `deployments[].model_id` to `models[].id`. Pick a deployment with `status: "ready"`, `lifecycle` other than `FAILED`, a usable registered model, the required capability, and compatible `modalities.inputs` and `modalities.outputs`. Registry readiness is not proof that a worker is reachable. `GET /v1/models/capabilities` helps discover tags; it is not a deployment list. `GET /v1/audio/capabilities` describes available speech contracts and a candidate catalog, not what is running. Some gateway builds do not enable speech routes.

Distinguish IDs: `model.id` identifies a registered model; `deployment.deployment_id` identifies a specific serving instance. Resolve IDs at runtime instead of hardcoding names, IDs, or assignments from a previous deployment. When testing or asked to use a particular model, pin its deployment rather than allowing automatic selection.

## Choose the right route

| Action | Route | Input and output |
| --- | --- | --- |
| Chat, summarization, reasoning, classification | `POST /v1/chat/completions` | Messages in, assistant text out. Use an advertised capability; not every application task has its own tag. |
| Clip VAD | `POST /v1/audio/vad` | WAV in, `result.segments` with start/end seconds out. |
| Clip transcription | `POST /v1/audio/transcriptions` | WAV in, `result.text` and optional `result.language` out. |
| Streaming VAD or ASR | `WS /v1/audio/realtime` | `streaming_vad` returns speech boundaries; `streaming_asr` returns partial/final transcripts. |
| Turn completion or projection | `WS /v1/audio/realtime` | `turn_completion` / `turn_projection` returns `turn` events, not VAD intervals. |
| Speech generation | `WS /v1/audio/realtime` | `streaming_tts` / `low_latency_tts`: text in, audio out; `full_duplex_speech`: audio in and out. |

## Chat and clip requests

For chat, send `{"capability":"chat","messages":[{"role":"user","content":"Summarize this paragraph."}],"stream":false}` and read `choices[0].message.content`. Omit `model` for capability routing. A `model` name or registry ID is a preference, not an exact deployment pin. For exact testing, use `POST /v1/console/runs` with `{"primary_id":"<deployment-id>","mode":"single","request":<chat-request>}` and check `attempts[0].error` before reading `attempts[0].message`. The standard chat gateway accepts only `stream:false`; realtime speech is a separate protocol. A capability tag does not imply a native tool-call or embedding API.

For supported multimodal chat deployments, use a `content` array with `{"type":"text","text":"Describe this."}` and at most one attachment across the whole request: `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}` or `{"type":"audio_url","audio_url":{"url":"data:audio/wav;base64,..."}}`. Use inline PNG/JPEG or PCM WAV, not remote URLs. Attachments are limited to 4 MiB decoded; WAV audio is limited to 30 seconds. Confirm the exact modality combination before sending.

For clip VAD or transcription, send `{"audio":{"url":"data:audio/wav;base64,..."},"deployment_id":"<deployment-id>"}`. For transcription, optionally send a language code the selected worker supports. This is JSON, not the OpenAI multipart transcription format. Read the result and `route.deployment_id`. A null or omitted deployment enables automatic routing, which can fall back after a backend error; an exact selection does not.

## Realtime speech protocol

1. Connect to `/v1/audio/realtime` using `ws` or `wss` and subprotocol `foundation.speech.v1`. Within five seconds send `{"type":"start","api_key":"<key>","capability":"turn_completion","deployment_id":"<deployment-id>"}`. Use an empty key only if the gateway is configured without authentication. A null ID selects by capability. Wait for `ready` and check its deployment ID before sending input.
2. Send JSON text frames. For audio, send `{"type":"audio","data":"<base64>"}` with raw **16 kHz mono signed PCM16 little-endian** bytes, not a WAV header. A 40 ms frame is 1,280 bytes; the limit is 500 ms per event. To use a WAV file, decode or resample it and send its PCM frames. For TTS send `{"type":"text","text":"Hello."}` (2,048 characters max per event). Use only inputs the actual deployed adapter consumes. In particular, the current turn-completion adapters should be given audio, not text alone. Send an assistant reference track only if the chosen projection worker supports it; it requires `track:"assistant"` and an absolute `offset_samples` on the 16 kHz timeline.
3. Receive output while sending input. After the last frame or prompt, send `{"type":"end_input"}` once and keep reading until `done`. One-shot speech uses the same session with one bounded clip or prompt and an automatic `end_input`. Live input does not guarantee incremental output. Do not replay a failed live session automatically.

| Output event | How to read it |
| --- | --- |
| `transcript` | `text` is a hypothesis; `final` marks committed output. Do not append every partial to the final transcript. |
| `speech` | `state` is `started` or `ended`; `offset_seconds` is relative to the input timeline. |
| `turn` | `complete` / `continue` assess whether a thought is finished. `yield` / `hold` suggest whether to take the floor or wait. `backchannel`, `wait`, and `interruption` are adapter-dependent. Optional `confidence` is a model score, not a calibrated probability. |
| `audio_output` | Decode `data` as raw PCM16LE at the `ready.sample_rate`; play in order or wrap it in a WAV container. |
| `done` | The session flushed. It is not a prediction or proof that a result was emitted. |

LiveKit Turn Detector typically emits scored `continue` / `complete` updates during a turn. Easy Turn buffers audio and emits one label after `end_input`, normally without a score; it may return no result for a very short clip. These are examples, not deployment assumptions. A turn signal should inform the agent's decision, not automatically trigger speech or a tool call.

For failures, distinguish HTTP `401` or an invalid-key close from unsupported capability/input, capacity, and worker failure. `1008` indicates a WebSocket policy or protocol rejection; `1011` can indicate a worker failure; `1013` can indicate capacity. Record `request_id`, capability and deployment ID without logging microphone frames, transcripts, or credentials. Do not silently switch a turn detector to VAD or claim inference succeeded because a model was listed as Ready.
