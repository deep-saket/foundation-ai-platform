# Realtime Speech Hosting Contract

Speech Lab separates clip operations, realtime sessions, and the research
shortlist. Candidates in `configs/models/speech_candidates.yaml` are proposed
evaluations. Listing one does not register, download, deploy, or certify it.
Candidates and operation controls without a matching Ready deployment are
disabled. A Ready candidate opens its exact deployment and matching profile.
Speech Lab uses the same deployment, action and results controls in both input
modes. **Single input** uses the HTTP clip API when the deployment supports it;
otherwise the console sends one WAV or text prompt over the realtime WebSocket
and automatically ends input. **Streaming input** opens the same deployment's
session for microphone audio or text messages. Clip-only models are not
presented as streaming-capable. Input mode does not imply incremental output:
for example, Easy Turn still emits one label at the end. Deployments can be
filtered by action (for example, clip and streaming ASR both count as speech to text).
The platform implements the worker contract. See the [DGX candidate rollout](DGX_SPEECH_CANDIDATES.md)
for CPU and CUDA adapters, setup instructions, and readiness requirements.
Existing clip VAD and ASR continue to use the
[clip API](DGX_SPEECH.md).

## Capability Profiles

| Capability | Session input | Worker output |
| --- | --- | --- |
| `streaming_vad` | Audio | Speech start/end events |
| `streaming_asr` | Audio | Partial and final transcript events |
| `turn_completion` | Audio and/or transcript text | Continue or complete signals; some workers also emit backchannel or wait |
| `turn_projection` | Audio, optionally separate speaker reference | Hold, yield, or interruption signals |
| `streaming_tts` | Incremental text | Audio chunks |
| `low_latency_tts` | Short text | Audio chunks |
| `full_duplex_speech` | Audio while output is playing | Concurrent audio chunks |

Unified ASR models can advertise both `transcription` (clip HTTP) and
`streaming_asr` (WebSocket) on a single registry entry. The low-latency TTS
profile is a selection label, not a measured latency guarantee. Turn signals
are exposed to the caller; they do not automatically trigger another service.
Some turn detectors use transcript context. The
[LiveKit v1.1-mini reference adapter](https://github.com/livekit/eot-bench)
scores an acoustic window on-device. An adapter can consume either input or
combine them if supported by the model. Some VAP adapters need two synchronized speaker
tracks. The browser sends one microphone track; an SDK client can supply an
aligned assistant reference track. Speech Lab is a test console, not a
WebRTC client or agent orchestration engine.

## Connect a Worker

1. Build a private adapter for the native model runtime. Expose `GET /health`
   and the appropriate clip and/or realtime routes. Translate native sample
   rates, codecs, model state, and interruption behavior inside the adapter.
2. Allowlist its URL in `serving.speech.worker_urls`, or retain
   `serving.speech.base_url` for a legacy worker. Changes require a gateway
   restart. For DGX Compose, explicitly pass a
   `LLM_PLATFORM__SERVING__SPEECH__WORKER_URLS` YAML-list setting in the gateway
   service environment when adding a new worker.
3. Register the worker's advertised model name with `engine: speech-http`
   and its capability list using `/v1/models/register`. Deploy it using
   `/v1/models/deploy` and the allowlisted worker endpoint. The gateway
   checks the health advertisement and activates a registry routing binding.
   Loading and stopping the native model remain the worker's responsibility.

Example worker health response:

```json
{"status":"ready","realtime_protocol":"foundation.speech.v1",
 "models":{"example-asr":["transcription","streaming_asr"]}}
```

## Session Protocol

Both connections use the WebSocket subprotocol `foundation.speech.v1`.
Clients connect to `/v1/audio/realtime` and send a JSON start event within
five seconds:

```json
{"type":"start","api_key":"<gateway key>","capability":"streaming_asr","deployment_id":null}
```

The gateway chooses a Ready deployment (or uses the exact deployment ID) and
connects to the allowlisted worker at `/internal/speech/realtime`. It sends
`{"type":"start","model":"example-asr","capability":"streaming_asr"}`. The
worker acknowledges with `{"type":"ready"}` before the gateway acknowledges
the client. The public acknowledgment includes the request ID, deployment
ID, and sample rate. The gateway key is never forwarded. Use WSS outside
loopback/SSH and restrict forward-proxy origins.

| Direction | JSON events |
| --- | --- |
| Client to worker | `audio` with base64 `data`; `text` with `text`; `end_input`; `interrupt` |
| Worker to client | `transcript` with `text` and `final`; `speech` with `state` and `offset_seconds`; `turn` with `state` and optional `confidence`; `audio_output` with `data`; `done` |

Audio is raw 16 kHz mono little-endian PCM16, not WAV. Chunks are at most
500 ms. For turn projection, `track: "assistant"` requires an absolute
`offset_samples` on the shared 16 kHz timeline; `track: "user"` is the default.
`end_input` stops audio and text in that direction but lets the worker flush.
The worker sends `done` only after final output. `interrupt` requests a stop
in generation. Its native semantics are the adapter's responsibility.

Sessions are pinned and never retried or replayed midstream. On failure, the
caller can open a new session. Client protocol and policy errors close with
`1008`, worker errors with `1011`, and capacity rejection with `1013`.
The default limit is eight active realtime sessions per gateway process and
five minutes per session. When running Uvicorn outside the supplied gateway
image/Compose commands, also use `--ws-max-size 24000 --ws-max-queue 8
--ws-per-message-deflate false`. Set proxy-level connection limits for
multi-process or shared deployments. Telemetry records routing, elapsed
session time and error type, without audio, text, or credentials.

## Verification

Run the [Python WAV example](../scripts/example_turn_detection.py) to compare
both turn-completion workers without a browser:

```bash
ffmpeg -i input.wav -ar 16000 -ac 1 -c:a pcm_s16le turn.wav
python -m scripts.example_turn_detection turn.wav
```

If gateway authentication is enabled, set `LLM_PLATFORM_API_KEY` or pass
`--key-stdin`. The example prints LiveKit's scored updates and Easy Turn's
single label after `end_input`. Use a clear, single spoken utterance.

Run `pytest tests/integration/test_realtime_speech.py` for the fake worker,
gateway event contracts, and loopback worker handshake. Before enabling a
real model, test its native event mapping, silence, backpressure, cancellation,
and reconnection. Benchmark interim/final ASR latency, turn prediction
accuracy, first audio latency, and interruption response separately.

## Discover exact routes before integrating

Call the authenticated `GET /v1/audio/capabilities` on the gateway. The
`realtime` section describes protocol contracts, `groups` is a research
catalog, and `deployments` lists exact registered speech workers and routes.
Choose a `registry_ready` entry with the capability, transport, and input/output
you need. Pin its `deployment_id` in your POST request or WebSocket start
message. Registry readiness is not an end-to-end inference check.

For LFM2.5-Audio, use `spoken_reply` for audio-to-audio and
`speech_synthesis` for one text prompt to speech. Both use the realtime
WebSocket but are turn-based: send `end_input` before expecting audio.
`full_duplex_speech` is a separate capability, not an alias for spoken replies.
