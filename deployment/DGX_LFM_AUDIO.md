# LFM2.5-Audio on DGX Spark

[Liquid AI LFM2.5-Audio-1.5B](https://huggingface.co/LiquidAI/LFM2.5-Audio-1.5B)
runs in an isolated CUDA worker using the pinned Liquid Audio runtime and
checkpoint. It does not replace Gemma or publish another host port. Settings,
the checkpoint revision, and task prompts live in `configs/deployments/speech-liquid-audio.yaml`.

| Speech Lab action | API capability | Input and output |
| --- | --- | --- |
| Speech to text | `transcription` | English PCM WAV to text via `POST /v1/audio/transcriptions`. |
| Speech synthesis (single prompt) | `speech_synthesis` | One text prompt to voiced PCM via `WS /v1/audio/realtime`. |
| Spoken reply (turn-based) | `spoken_reply` | One WAV or a microphone turn to voiced PCM via the same WebSocket. |

The audio worker waits for `end_input` before generating speech, but sends
playable PCM before the model finishes generating longer replies. The pinned
Liquid detokenizer decodes overlapping prefixes; one codec frame of right
context is held back until the next decode or end of generation. This trades
some repeated decoding for continuous audio without resetting the codec at each
chunk. The first decode needs four audio-code frames (320 ms of generated audio,
not a wall-clock latency estimate). Short replies can finish before that
threshold. An interrupt or disconnect discards queued audio and cancels the
current generation; it does not start a new turn on the same connection.

Speech Lab
sends it automatically for single input. Microphone mode requires **End input**.
There is no simultaneous speaking/listening, native streaming ASR, or
persistent conversation history in this integration. Use short prompts: the
worker limits input to 30 seconds and bounds generation.

## Rollout

Check available unified memory on the DGX first; allow at least 10 GiB of
headroom and do not start alongside a memory-starved fleet. Append
`deployment/compose.dgx-lfm-audio.yaml` last to the existing DGX Compose stack.
For a base-only deployment, combine `deployment/compose.dgx-gemma.yaml` with
the LFM overlay.
The base image `foundation-gemma-e2b-vllm:multimodal` must already be available
locally, as for the other CUDA speech workers. The overlay keeps the existing
worker allowlist; use `DGX_LFM_AUDIO_WORKER_URLS` for a customized deployment.

1. Start only `lfm-audio` with `up -d --no-deps --build --wait lfm-audio`.
2. Check private inference before enabling it. The first boot downloads the
   checkpoint to the named volume. Do not delete that cache to retry startup.
3. Apply the overlay to the `gateway` with `up -d --no-deps --build --wait gateway`.
4. From the same Compose project run `exec gateway python register_dgx_lfm_audio.py`.
5. Use a non-private 16 kHz mono PCM16 WAV to verify exact gateway routing:

```bash
python -m scripts.smoke_test_dgx_native_speech LFM2.5-Audio-1.5B fixture.wav --key-stdin
```

On the Mac using the existing SSH forward, open
[Speech Lab](http://127.0.0.1:18000/ui/#speech) and select `LFM2.5-Audio-1.5B`.
The deployment also appears in **Deployments** and the existing action filter.
Use the gateway API key from the deployment's secret configuration, never the
upstream checkpoint token or the private worker URL.

The worker handles one inference session at a time. A busy worker rejects new
sessions; retry explicitly after the current request completes. If inference
fails, inspect the private worker log and available memory. To roll back,
unload the exact deployment ID through the gateway, stop only `lfm-audio`, and
keep the checkpoint cache. Verify the gateway and the other workers afterward.
