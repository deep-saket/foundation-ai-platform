# Speech and chat deployment audit

Snapshot: 2026-12-15, authenticated DGX inventory at audit time; IDs below are unambiguous eight-character deployment-ID prefixes. Ready is a registry state, not a fresh inference or health proof. Worker settings are observed in the checkout, not assertions about effective live environment or image overrides. This section records what the old UI and checked-out workers did before the transparency changes.

| Ready DGX model / ID | Gateway exposure | Adapter-side conditioning or transformation found in checkout |
|---|---|---|
| Gemma 4 E2B / 671cc553 | Chat; text, text+image, text+audio → text | Old browser UI filled an empty audio message with “Respond to the user's spoken message.” and an empty image with “Describe this image.”, and could replace earlier audio with a synthetic omission marker. This was in the multimodal chat UI (including Escalation Lab for blank attachment prompts), not the speech endpoint. The native model chat template is separate from browser prompt text. Read aloud is local browser/system speech, not audio generation by Gemma. |
| Silero VAD v6 / 6d542ecb | Clip VAD | WAV → mono 16 kHz; threshold 0.5, minimum speech 100 ms. |
| faster-whisper base.en / 6b3d00a2 | Clip ASR | WAV → mono 16 kHz; English, beam size 1, internal VAD filter enabled. |
| FireRedVAD / 368e8e14 | Clip and streaming VAD | Threshold 0.4, native streaming detector reused for clip. |
| TEN-VAD / 4d8a2185 | Clip and streaming VAD | Threshold 0.5, 256-sample hops. |
| Pocket TTS / 523ecd52 | Streaming and low-latency TTS | Alba preset prompt state; each submitted text is a new utterance. |
| LiveKit Turn Detector v1.1-mini / ceb4a658 | Turn completion | Audio scoring at threshold 0.2; generic route can accept text, but this worker uses audio, not text. |
| Nemotron Speech Streaming 0.6B / 6660ae89 | Clip and native streaming ASR | NeMo-Speech.cpp bridge, English configured; no general chat instruction. |
| VAP / 466feeb2 | Turn projection | Mono model using Mimi features, hold/yield threshold 0.55; no assistant reference track in this adapter. |
| Voxtral Mini 4B Realtime / 63f9533d | Native streaming ASR only | vLLM Realtime bridge; not the chat endpoint or clip ASR. |
| Nemotron Labs Unified ASR / 00a97c47 | Clip and buffered streaming ASR | Checkpoint language prompt (automatic by default, override on clip); 560 ms chunk + 560 ms first lookahead. Old be0104e8 record is unloaded. |
| Parakeet Unified English / 3e811fa0 | Clip and buffered streaming ASR | English fixed; same buffered sizes. Old 28aee57f record is unloaded. |
| Qwen3-TTS / 519aa5c7 | Streaming and low-latency TTS | Ryan/English, native chunk size 8, up to 512 tokens, sampling disabled. Both capabilities use the same path. |
| Kyutai semantic VAD / 7d6f0aa3 | Turn projection | Stateful Mimi path and smoothed pause score, threshold 0.5; mapped to turn signals. |
| Moshi / 875b8311 | Full-duplex speech | Stateful Mimi codec and speech-generated audio; no custom role prompt configured in this adapter. |
| MOSS-TTS-Realtime / 37d68420 | Streaming TTS | Each supplied text creates a new native session, sent as final; no persistent text/prosody context across events. |
| Easy Turn / 278dabc0 | Turn completion | Hidden recipe prompt keyed by `<TRANSCRIBE> <BACKCHANNEL> <COMPLETE>`; mel input and bounded result after end_input. Generic turn profile is not proof of incremental model output. |
| CosyVoice 3 / 482c6d17 | Streaming TTS | Adapter automatically sends an operator-configured reference WAV and its fixed Chinese reference transcript; native PCM is resampled for transport. |
| LFM2.5-Audio-1.5B / 81872504 | Clip ASR, single-prompt synthesis, turn-based spoken reply | Worker injects separate task prompts: “Perform ASR.”, “Perform TTS. Use the US female voice.”, or “Respond with interleaved text and audio.” Config defaults: 30 s input, 240 tokens; reply temperature 0.8/top-k 4, synthesis 0.8/top-k 64. The existing worker waits for end_input and generates a turn, not a duplex call. |

PersonaPlex exists as an optional gated checkout configuration (NATF2 and role prompt), but is not in live inventory. Mac configured local Gemma and DiffusionGemma endpoints (127.0.0.1:8080 and :8090) refused connection in this snapshot; no live Mac model confirmed. Speech Lab routes separately from browser chat; browser WAV and microphone input are normalized to gateway 16 kHz mono PCM, not routed through the chat fallback prompts.

## Direct checks and interpretation

- The DGX Gemma chat endpoint answered a synthetic audio-only question, “What is ten plus two?”, with “12” both with no text part and with an explicit user-authored instruction. The audio-only request did not need a browser placeholder.
- The old Fleet LFM shortcut selected the `transcription` operation, which returned the question as text. The same deployment returned a spoken “12” through the `spoken_reply` operation. Changing operations is not a model switch.
- The browser is a client: compare its redacted request inspector with the gateway API contract. Media bytes and credentials are omitted from display, not from requests. Browser **Read aloud** is separate from native model audio output.
- A backend may add its own chat template, task preset, language token, or speaker conditioning. Treat these audit notes as source observations, not live attestations. Runtime metadata should explicitly say when a deployment does not report verified settings.
