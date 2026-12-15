# Gemma 4 E2B on DGX Spark

The dedicated Compose project runs `google/gemma-4-E2B-it` in vLLM on the
GB10 GPU and registers it with the FastAPI gateway under `chat`. It uses
an isolated SQLite volume, a persistent model cache, and a pinned model
revision. The gateway binds to `127.0.0.1:18000` by default. vLLM has no
published port. This profile accepts text with one optional image or audio
attachment and returns text, with a 4,096-token context.

Run from the repository root on the DGX. Docker Compose and a working
NVIDIA CDI device (`nvidia-ctk cdi list`) are required. Use `sudo` where
the DGX requires it for Docker access.

```sh
umask 077
test -f deployment/.env.dgx-gemma || printf 'LLM_PLATFORM_API_KEY=gw_%s\nVLLM_API_KEY=vllm_%s\n' \
  "$(openssl rand -hex 32)" "$(openssl rand -hex 32)" > deployment/.env.dgx-gemma
sudo docker compose --env-file deployment/.env.dgx-gemma \
  -f deployment/compose.dgx-gemma.yaml up -d --build
```

Inspect status with `ps` or `logs -f vllm` using the same Compose arguments.
The initial image and model downloads can take considerable time. The gateway
applies migrations and registers Gemma after vLLM reports readiness.

From the DGX, verify a capability-only request through the gateway:

```sh
. deployment/.env.dgx-gemma
curl --fail-with-body --max-time 90 \
  -H "Authorization: Bearer $LLM_PLATFORM_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"capability":"chat","messages":[{"role":"user","content":"What is 7 times 6?"}],"max_tokens":48,"temperature":0}' \
  http://127.0.0.1:18000/v1/chat/completions
```

For access from another machine, forward DGX loopback with SSH using
`ssh -N -L 18000:127.0.0.1:18000 USER@DGX_HOST` and use the same URL with
the gateway key. `docker compose stop` preserves the model and registry data.

Open `http://127.0.0.1:18000/ui/` through the tunnel and enter the gateway
key under **API access**. Deployments shows the registry and per-worker
in-flight counts. Playground pins an exact Ready deployment and inspects
request and response JSON. Escalation Lab compares two compatible deployments
or retries a backend failure on the secondary. With one Ready deployment,
only a primary run is available. The request table shows the latest 100
gateway events and exports the filtered selection as CSV. The console
does not store prompt or response text in telemetry.

The Playground and Escalation Lab enable attachments based on the selected
deployments. Select a PNG, JPEG, or PCM WAV file up to 4 MiB. WAV clips are
limited to 30 seconds. Comparison and fallback require both deployments to
support the attachment's modality.

Select **Record voice**, grant microphone access, and select **Stop recording**
when finished. Recording stops automatically after 29 seconds. Preview the clip
and send it with or without a typed prompt. Microphone capture needs a compatible
browser over the localhost tunnel or HTTPS. The clip is converted to mono PCM WAV
in the browser and sent only when you submit. The gateway accepts one media part
per request. In Playground, a new attachment replaces earlier audio in the model
context while the clips remain playable in the conversation. Start a new
conversation to replace an image from an earlier turn.

Select **Read aloud** on a reply to hear it through a local system voice if the
browser exposes one. Gemma returns text. Read-aloud does not request audio from
Gemma or use cloud speech synthesis. This is turn-based voice, not a live call.

For independent speech detection and speech-to-text models alongside Gemma,
see [DGX Speech Serving](DGX_SPEECH.md).

Existing text requests still use a string for `messages[].content`. For
multimodal calls to `/v1/chat/completions`, use content parts:

```json
{
  "capability": "chat",
  "messages": [{
    "role": "user",
    "content": [
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,<encoded pixels>"}},
      {"type": "text", "text": "Describe this image."}
    ]
  }]
}
```

For audio use `audio_url` with `data:audio/wav;base64,...` and a spoken WAV.
The gateway only accepts inline media. Set `DGX_IMAGE_LIMIT=0` or
`DGX_AUDIO_LIMIT=0` to disable either input on the DGX. The registry keeps
enabled input combinations and outputs in `deployment.metadata.modalities`.
The vLLM adapter handles these inputs and legacy deployments default to text.
Media requests require an already Ready deployment. This profile leaves video
disabled. Adding another chat input requires a validated content part and an
adapter that handles it. Audio and image generation require separate output
contracts and a backend capable of producing those types.

[NVIDIA DGX Spark vLLM playbook](https://github.com/NVIDIA/dgx-spark-playbooks/blob/main/nvidia/vllm/README.md)
