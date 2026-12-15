# DGX Speech Serving

Speech Lab adds clip-based voice activity detection (VAD) and automatic speech
recognition (ASR, or speech-to-text) alongside Gemma. VAD returns time ranges.
ASR returns text and language. Neither operation generates speech. The reference
models are Silero VAD v6 and English-only Whisper Base via
[faster-whisper](https://github.com/SYSTRAN/faster-whisper).

## Deploy

From the repository root, use the existing DGX Gemma environment file:

```bash
docker compose --env-file deployment/.env.dgx-gemma \
  -f deployment/compose.dgx-gemma.yaml \
  -f deployment/compose.dgx-speech.yaml up -d --build --wait
```

First start downloads pinned Whisper weights into the `speech-weights` volume.
The worker loads once, runs on CPU, and publishes no host port. The gateway
waits for health before enrolling the models in the existing SQLite registry.
No schema migration is needed. For rollout onto an already running stack, start
`speech` with `--no-deps` first, then rebuild `gateway` with `--no-deps` once
the worker is healthy. This leaves Gemma running.

Open [Speech Lab](http://127.0.0.1:18000/ui/#speech) through the existing SSH
tunnel. Choose a task and either a Ready deployment or automatic routing.
Record or upload a clip. Run VAD for seekable intervals, or switch to ASR and
analyze the same clip for a transcript. Recording and submission are explicit.

## API

Both routes accept JSON with `audio.url` as a base64 PCM WAV data URL
(maximum 4 MiB and 30 seconds), and an optional `deployment_id`. Send the
existing gateway bearer key. No arbitrary audio URLs are fetched.

| Method and route | Request fields | Result fields |
| --- | --- | --- |
| `POST /v1/audio/vad` | `audio`, `deployment_id?` | `result.segments` with `start` and `end` in seconds |
| `POST /v1/audio/transcriptions` | `audio`, `deployment_id?`, `language?` (e.g. `"en"`) | `result.text`, `result.language` |

```json
{"audio": {"url": "data:audio/wav;base64,<encoded WAV>"}, "deployment_id": null}
```

Responses include a `request_id` and routing metadata. Silence produces an
empty interval list or transcript. This is the platform JSON contract, not
the OpenAI multipart transcription API. Invalid WAVs return `422`; an
incompatible deployment or language returns `400`; unavailable workers return
`502`. Automatic selection tries one other Ready deployment after a backend
failure when available. Exact selections never fall back. Audio and transcripts
are excluded from telemetry.

## Operate and Extend

The worker catalog lives in `configs/deployments/speech.yaml`. Use a pinned
CTranslate2-compatible revision when replacing Whisper. The `speech-http`
adapter targets the trusted `serving.speech.base_url` and derives the
deployment modality profile after checking the worker's advertised model and
capability. A replacement worker can implement the `/health` and private
inference contracts. A different transport can implement `ISpeechServer`
without changing the public API or schema.

`/v1/models/unload` detaches a deployment from routing without stopping the
worker. The DGX enrollment script reattaches configured models on gateway
restart. To remove speech from the stack, detach its deployments and start
without the overlay. Do not publish the private worker port. Use upstream
request size and rate limits for shared gateways. This profile does not
implement live streaming or continuous transcription.

For streaming and full-duplex models, use the separate
[Realtime Speech Hosting Contract](REALTIME_SPEECH.md). The existing CPU
worker remains clip-only.

Run `pytest tests/integration/test_speech.py` to test the gateway and adapter
without loading model weights. After rollout, verify speech and silence on
both routes and check that Gemma still serves chat.
