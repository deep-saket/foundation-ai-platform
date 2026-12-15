# DGX Speech Candidates

The candidate catalog lists all 16 requested models. Deployment status in
Speech Lab is derived from the platform registry, not from this shortlist.
The first CPU overlay adds native adapters while leaving the Gemma GPU
container and the existing Silero/Whisper worker unchanged.

| Model | Runtime integration | Capability |
| --- | --- | --- |
| [FireRedVAD](https://huggingface.co/FireRedTeam/FireRedVAD) | Pinned streaming checkpoint on CPU | Clip and streaming VAD |
| [TEN-VAD](https://pypi.org/project/ten-vad/1.0.6.10/) | Pinned ARM64 wheel | Clip and streaming VAD |
| [Kyutai Pocket TTS](https://github.com/kyutai-labs/pocket-tts) | Pinned Python runtime on CPU with Alba preset | Streaming and low-latency TTS |
| [LiveKit v1.1-mini](https://github.com/livekit/eot-bench) | Pinned local inference wheel on CPU | Acoustic turn completion |

The VAD worker maintains frame state for one session per model. FireRed
also uses that detector for the clip endpoint. The LiveKit adapter scores
the recent audio window and uses total turn samples; text is not used by
this specific adapter. Pocket TTS generates each submitted text as a separate
utterance and resamples the result to the platform's PCM16LE transport. It
does not accept voice references from API callers.

TEN-VAD has [additional use restrictions](https://github.com/TEN-framework/ten-vad/blob/main/LICENSE).
Review them before distribution or use outside your own application.

## Rollout

From the repository root on the DGX, with the existing environment file:

```bash
compose=(docker compose --env-file deployment/.env.dgx-gemma
  -f deployment/compose.dgx-gemma.yaml -f deployment/compose.dgx-speech.yaml
  -f deployment/compose.dgx-speech-cpu.yaml)
"${compose[@]}" up -d --no-deps --build --wait speech-cpu
"${compose[@]}" up -d --no-deps --build --wait gateway
```

The worker has no published port. Weights go in a named cache volume, not
in Git. Gateway startup attaches the advertised models idempotently. The
existing Speech Lab URL is `http://127.0.0.1:18000/ui/#speech`.

From the client repo, supply a non-private 16 kHz mono PCM16 sample:

```bash
LLM_PLATFORM_API_KEY=... python -m scripts.smoke_test_dgx_speech_cpu clip.wav
```

This checks voiced/silent clips and streaming boundaries for both detectors,
native turn events, and generated PCM on both TTS profiles.

## Native Speech Rollout

The following overlays describe an existing downstream DGX fleet. They are
not required for the base clip and CPU stacks documented above.

### Acceptance Checks

| Profile | Minimum pass condition |
| --- | --- |
| Clip and streaming ASR | Known fixture phrase appears in the clip result (where supported) and the final transcript; at least one nonempty partial arrives before the final. |
| Turn completion and projection | Worker emits a valid native state for a bounded fixture. A single fixture does not establish turn accuracy or interruption latency. |
| Streaming synthesis and duplex | The gateway emits non-silent PCM, and Speech Lab schedules it for Web Audio playback. For duplex, use microphone input, not a text-only request. |

### Compose Order

Use the base and CPU overlays above, then append the following files in order:
`compose.dgx-asr.yaml`, `compose.dgx-voxtral.yaml`,
`compose.dgx-unified-asr.yaml`, `compose.dgx-vap.yaml`,
`compose.dgx-qwen-tts.yaml`, `compose.dgx-mimi.yaml`, then optionally
`compose.dgx-native-tts.yaml`. Each overlay extends the gateway's explicit
worker allowlist, so do not reorder the list. Use the existing Compose project,
environment file, and volumes. Do not copy gateway credentials into the repo.

| Candidate | Adapter and expected behavior |
| --- | --- |
| NVIDIA Nemotron Speech Streaming 0.6B | ARM64 NeMo-Speech.cpp on CPU; clip and native partial/final recognition |
| Voxtral Mini 4B Realtime | Private vLLM CUDA worker and Realtime ASR bridge; independent of Gemma |
| Nemotron Labs Unified ASR 0.6B | NeMo CPU RNN-T decode, checkpoint language prompts, clip and buffered streaming |
| Parakeet Unified English 0.6B | English-only NeMo CPU RNN-T, clip and buffered streaming |
| VAP | Mono MaAI projection on CPU; hold/yield only, not two-speaker interruption scoring |
| Kyutai semantic VAD | Native CUDA delayed-streams semantic pause head mapped to hold/yield |
| Qwen3-TTS | CUDA CustomVoice with configured Ryan voice, streaming PCM |
| Moshi | Optional `duplex` service; native Mimi codec and speech-to-speech audio, one session per model |
| CosyVoice 3 | Optional `native-tts` service; pinned vLLM-Omni, verified local tokenizer cache, and checksummed demo reference. Require native PCM probe before enrollment. |
| MOSS-TTS-Realtime | Optional `native-tts` service; pinned native session server and codec. Require native PCM probe before enrollment. |
| Easy Turn | Optional `easy-turn` service; pinned WeNet recipe and tokenizer with four-state mapping. Scores the buffered clip at `end_input`; not continuous VAD. |
| NVIDIA PersonaPlex | Optional `gated-duplex` service; NVIDIA native role and voice conditioning. Cannot validate or enroll without [authorized weight access](https://huggingface.co/nvidia/personaplex-7b-v1). |

Start the named workers separately from the gateway using `up -d --no-deps
--build SERVICE`. Check memory before adding CUDA workers to the unified DGX
memory pool. A cold download may take tens of minutes; check private logs
before restarting a service. Worker ports are not published on the host.

Probe each private endpoint from a container on the Compose network before
registration, using a non-private 16 kHz mono PCM16 WAV with enough speech to
produce a partial transcript:

```bash
python -m scripts.probe_dgx_speech_worker http://moshi:8000 clip.wav Moshi full_duplex_speech
```

After the private probe passes, apply the corresponding gateway overlay and
run registration inside `gateway`. Use `register_dgx_native_asr.py` for the
ASR bridge and `register_dgx_additional_speech.py SERVICE --model NAME` for
the additional workers. `tts-bridge` and `mimi` require the exact model name;
the probe URL is `http://tts-bridge:8000` for either native synthesizer.
Verify authenticated routing:

```bash
python -m scripts.smoke_test_dgx_native_speech Moshi clip.wav --key-stdin
```

Then select the exact deployment in Speech Lab, verify microphone or text
input, and inspect the transcript, turn events, or audio playback. A health
response alone does not validate inference. Do not promote partial runtimes or
relabel unsupported behavior to get a model into the selector. See the
[worker contract](REALTIME_SPEECH.md) for extension and transport details.

For PersonaPlex, an authorized operator must accept the model terms and use a
read-scoped token in a protected file on the DGX. Set `DGX_PERSONAPLEX_HF_TOKEN_FILE`
to the absolute path (default `/run/foundation-secrets/personaplex-hf-token`).
Compose mounts it only in the gated worker. Never paste it in the UI, chat, or
repository. Allow for the second 7B model's memory use before starting it.

The DGX shares memory between CPU and CUDA workloads. Check `free -h` and
container usage together before starting PersonaPlex. Do not start it alongside
the existing fleet if only swap or a few GiB of available memory remain.
Schedule a capacity change before testing; do not silently unload live models.
