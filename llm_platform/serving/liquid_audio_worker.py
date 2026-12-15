"""Private, turn-based worker for Liquid's native audio model runtime."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import asynccontextmanager
from pathlib import Path
from dataclasses import dataclass
from threading import Event, Lock
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from llm_platform.schemas.enums import Capability
from llm_platform.schemas.modalities import decode_media
from llm_platform.schemas.realtime_speech import (
    INPUT_EVENTS,
    PCM_RATE,
    SPEECH_PROTOCOL,
    AudioChunk,
    WorkerStart,
)
from llm_platform.schemas.runtime_metadata import (
    LFM_AUDIO_TEMPERATURE, LFM_AUDIO_TOP_K, LFM_PUBLIC_PROMPTS, LFMDeclaration, LFMDefaults,
)
from llm_platform.schemas.speech import (
    SpeechWorkerHealth,
    SpeechWorkerRequest,
    Transcription,
)
from llm_platform.utils.config_loader import ConfigLoader

logger = logging.getLogger(__name__)
SESSION_CAPABILITIES = {Capability.SPEECH_SYNTHESIS, Capability.SPOKEN_REPLY}
CAPABILITIES = [Capability.TRANSCRIPTION, *sorted(SESSION_CAPABILITIES)]
# Pinned liquid-audio 1.3.0: six 320-sample hops at 24 kHz = 80 ms per code frame.
# The causal decoder's overlap-add tail (480 samples) and resampling filter
# fit within one codec frame. Hold it until another frame arrives or at EOS.
PCM_BYTES_PER_CODEC_FRAME = PCM_RATE * 80 // 1000 * 2
PCM_BYTES_PER_EVENT = PCM_RATE * 40 // 1000 * 2
FIRST_DECODE_FRAMES = 4
NEXT_DECODE_FRAMES = 8


def _progressive_pcm(
    frames: Iterator[Any], decode: Callable[[list[Any]], bytes], cancelled: Event
) -> Iterator[bytes]:
    """Decode stable prefixes without restarting the causal decoder mid-utterance."""
    prefix: list[Any] = []
    emitted = 0
    next_decode = FIRST_DECODE_FRAMES

    def decode_prefix() -> bytes:
        pcm = decode(prefix)
        if len(pcm) != len(prefix) * PCM_BYTES_PER_CODEC_FRAME:
            raise RuntimeError("Unexpected LFM detokenizer output length.")
        return pcm

    for frame in frames:
        if cancelled.is_set():
            return
        prefix.append(frame)
        if len(prefix) == next_decode:
            pcm = decode_prefix()
            stable_end = len(pcm) - PCM_BYTES_PER_CODEC_FRAME
            if cancelled.is_set():
                return
            yield pcm[emitted:stable_end]
            emitted = stable_end
            next_decode += NEXT_DECODE_FRAMES
    if prefix and not cancelled.is_set():
        pcm = decode_prefix()
        if not cancelled.is_set():
            yield pcm[emitted:]



class LiquidAudioConfig(BaseModel):
    """Pinned checkpoint and operating limits for one isolated CUDA worker."""

    name: str
    source: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    memory_gb: int = Field(ge=1)
    audio_seconds: int = Field(ge=1, le=30)
    max_tokens: int = Field(ge=32, le=512)
    transcription_prompt: str
    synthesis_prompt: str
    reply_prompt: str

    @classmethod
    def load(cls) -> LiquidAudioConfig:
        """Load the configured checkpoint and model prompts."""
        return ConfigLoader("FOUNDATION_LIQUID_AUDIO").load("configs/deployments/speech-liquid-audio.yaml", cls)


@dataclass(frozen=True)
class SpokenReplyInput:
    pcm: bytes
    text: str
    system_prompt: str | None


class LiquidAudioRuntime:
    """Translate platform inputs to model turns; retain no user session history."""

    def __init__(self, config: LiquidAudioConfig) -> None:
        from huggingface_hub import snapshot_download
        from liquid_audio import LFM2AudioModel, LFM2AudioProcessor

        self.config = config
        snapshot = Path(snapshot_download(config.source, revision=config.revision))
        self.processor: Any = LFM2AudioProcessor.from_pretrained(snapshot, device="cuda").eval()
        self.model: Any = LFM2AudioModel.from_pretrained(snapshot, device="cuda").eval()
        # Load the decoder before registering any audio output capabilities.
        _ = self.processor.audio_detokenizer

    def _turn(self, prompt: str, *, pcm: bytes = b"", text: str = "") -> Any:
        import numpy as np
        import torch
        from liquid_audio import ChatState

        chat = ChatState(self.processor)
        chat.new_turn("system")
        chat.add_text(prompt)
        chat.end_turn()
        chat.new_turn("user")
        if pcm:
            audio = torch.from_numpy(np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768)
            chat.add_audio(audio.unsqueeze(0), PCM_RATE)
        if text:
            chat.add_text(text)
        chat.end_turn()
        chat.new_turn("assistant")
        return chat

    def transcribe(self, container: bytes) -> Transcription:
        """Transcribe a validated WAV without advertising incremental ASR."""
        import soundfile
        import torch
        from torchaudio.functional import resample

        samples, rate = soundfile.read(io.BytesIO(container), dtype="float32", always_2d=True)
        if len(samples) > rate * self.config.audio_seconds:
            raise ValueError("Audio exceeds the configured duration limit.")
        with torch.inference_mode():
            audio = resample(torch.from_numpy(samples.mean(axis=1)), rate, PCM_RATE)
            pcm = (audio.clamp(-1, 1) * 32767).short().numpy().astype("<i2").tobytes()
            chat = self._turn(self.config.transcription_prompt, pcm=pcm)
            tokens = [int(token.item()) for token in self.model.generate_sequential(**chat, max_new_tokens=self.config.max_tokens)
                      if token.numel() == 1]
            return Transcription(text=self.processor.text.decode(tokens, skip_special_tokens=True).strip())

    def generate(self, capability: Capability, data: bytes | str | SpokenReplyInput, cancelled: Event) -> Iterator[bytes]:
        """Decode one bounded native audio response to the gateway's PCM clock."""
        import torch
        from torchaudio.functional import resample

        with torch.inference_mode():
            if capability == Capability.SPOKEN_REPLY and isinstance(data, (bytes, SpokenReplyInput)):
                if isinstance(data, SpokenReplyInput):
                    prompt = self.config.reply_prompt if data.system_prompt is None else data.system_prompt
                    chat = self._turn(prompt, pcm=data.pcm, text=data.text)
                else:
                    chat = self._turn(self.config.reply_prompt, pcm=data)
                tokens = self.model.generate_interleaved(**chat, max_new_tokens=self.config.max_tokens,
                                                          audio_temperature=LFM_AUDIO_TEMPERATURE,
                                                          audio_top_k=LFM_AUDIO_TOP_K[capability])
            elif capability == Capability.SPEECH_SYNTHESIS and isinstance(data, str):
                chat = self._turn(self.config.synthesis_prompt, text=data)
                tokens = self.model.generate_sequential(**chat, max_new_tokens=self.config.max_tokens,
                                                        audio_temperature=LFM_AUDIO_TEMPERATURE,
                                                        audio_top_k=LFM_AUDIO_TOP_K[capability])
            else:
                raise ValueError("Invalid input for the selected audio capability.")
            def codec_frames() -> Iterator[Any]:
                for token in tokens:
                    if cancelled.is_set():
                        return
                    # A special audio EOS token is not a codec frame.
                    if token.numel() == 8 and bool(((token >= 0) & (token < 2048)).all()):
                        yield token.clone()

            def decode(frames: list[Any]) -> bytes:
                waveform = self.processor.decode(torch.stack(frames, dim=1).unsqueeze(0))
                pcm = resample(waveform.float(), 24000, PCM_RATE).clamp(-1, 1)
                return (pcm * 32767).short().cpu().numpy().astype("<i2").tobytes()

            yield from _progressive_pcm(codec_frames(), decode, cancelled)


class TurnInput:
    """Bound the audio or text accepted before an explicit end-of-input event."""

    def __init__(self, capability: Capability, max_audio_bytes: int, system_prompt: str | None = None) -> None:
        self.capability = capability
        self.system_prompt = system_prompt
        self.max_audio_bytes = max_audio_bytes
        self.audio = bytearray()
        self.text = ""

    def push(self, raw: str) -> bytes | str | SpokenReplyInput | None:
        """Return the completed input or reject unsupported/oversized frames."""
        event = INPUT_EVENTS.validate_json(raw)
        if event.type == "end_input":
            if self.capability == Capability.SPOKEN_REPLY:
                if self.audio and len(self.audio) < PCM_RATE // 2:
                    raise ValueError("Provide at least a quarter second of audio or omit audio.")
                if self.text.strip() or (self.audio and self.system_prompt is not None):
                    return SpokenReplyInput(bytes(self.audio), self.text, self.system_prompt)
                if self.audio:
                    return bytes(self.audio)
            if self.capability == Capability.SPEECH_SYNTHESIS and self.text.strip():
                return self.text.strip()
            raise ValueError("Provide a text prompt or at least a quarter second of audio.")
        if event.type == "interrupt":
            self.audio.clear()
            self.text = ""
        elif event.type == "audio" and self.capability == Capability.SPOKEN_REPLY and event.track != "assistant":
            chunk = base64.b64decode(event.data)
            if len(self.audio) + len(chunk) > self.max_audio_bytes:
                raise ValueError("Audio exceeds the configured duration limit.")
            self.audio.extend(chunk)
        elif (event.type == "text" and self.capability in SESSION_CAPABILITIES
              and not self.text and event.text.strip()):
            self.text = event.text
        else:
            raise ValueError("Invalid input for the selected audio capability.")
        return None


async def _generate(socket: WebSocket, runtime: LiquidAudioRuntime, capability: Capability, data: bytes | str | SpokenReplyInput) -> None:
    cancelled = Event()
    loop = asyncio.get_running_loop()
    output: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=2)

    def enqueue(pcm: bytes | None) -> bool:
        if cancelled.is_set():
            return False
        pending = asyncio.run_coroutine_threadsafe(output.put(pcm), loop)
        while not cancelled.is_set():
            try:
                pending.result(timeout=0.05)
                return True
            except FutureTimeout:
                pass
        pending.cancel()
        return False

    def produce() -> None:
        try:
            # Keep the synchronous generator on one thread: Torch inference
            # mode and the model's cache belong to that thread.
            for pcm in runtime.generate(capability, data, cancelled):
                if not enqueue(pcm):
                    break
        finally:
            enqueue(None)

    running = asyncio.create_task(run_in_threadpool(produce))
    listening = asyncio.create_task(socket.receive_text())
    next_chunk = asyncio.create_task(output.get())
    sent = False
    try:
        while True:
            await asyncio.wait((next_chunk, listening), return_when=asyncio.FIRST_COMPLETED)
            if listening.done():
                listening.result()  # Propagate disconnect; new input cancels this reply.
                await socket.close(code=1000)
                return
            pcm = next_chunk.result()
            if pcm is None:
                await running  # Report generation failures before declaring success.
                if sent:
                    await socket.send_json({"type": "done"})
                await socket.close(code=1000 if sent else 1011)
                return
            for offset in range(0, len(pcm), PCM_BYTES_PER_EVENT):
                if listening.done():
                    listening.result()
                    await socket.close(code=1000)
                    return
                chunk = AudioChunk(
                    type="audio_output", data=base64.b64encode(pcm[offset:offset + PCM_BYTES_PER_EVENT]).decode()
                )
                await socket.send_text(chunk.model_dump_json(exclude_none=True))
                sent = True
                # Don't queue the entire reply ahead of playback.
                await asyncio.wait((listening,), timeout=0.035)
            next_chunk = asyncio.create_task(output.get())
    finally:
        cancelled.set()
        listening.cancel()
        next_chunk.cancel()
        await asyncio.gather(running, listening, next_chunk, return_exceptions=True)


def create_app(load: Callable[[], LiquidAudioRuntime] | None = None) -> FastAPI:
    """Expose the platform worker protocol with a replaceable runtime for tests."""
    runtime: LiquidAudioRuntime
    lock = Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        nonlocal runtime
        runtime = load() if load else LiquidAudioRuntime(LiquidAudioConfig.load())
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    def health() -> SpeechWorkerHealth:
        return SpeechWorkerHealth(status="ready", realtime_protocol=SPEECH_PROTOCOL,
                                  models={runtime.config.name: [str(cap) for cap in CAPABILITIES]})

    @app.get("/internal/speech/runtime-metadata")
    def runtime_metadata(model: str) -> LFMDeclaration:
        config = runtime.config
        if model != config.name:
            raise HTTPException(404, "Model is not loaded.")
        prompts = {
            Capability.TRANSCRIPTION: config.transcription_prompt,
            Capability.SPEECH_SYNTHESIS: config.synthesis_prompt,
            Capability.SPOKEN_REPLY: config.reply_prompt,
        }
        return LFMDeclaration(
            model=config.name,
            spoken_reply_controls=True,
            public_presets=[cap for cap, prompt in prompts.items() if prompt == LFM_PUBLIC_PROMPTS[cap]],
            operations={
                cap: LFMDefaults(
                    max_new_tokens=config.max_tokens,
                    max_audio_seconds=config.audio_seconds if cap != Capability.SPEECH_SYNTHESIS else None,
                    audio_temperature=LFM_AUDIO_TEMPERATURE if cap in LFM_AUDIO_TOP_K else None,
                    audio_top_k=LFM_AUDIO_TOP_K.get(cap),
                ) for cap in CAPABILITIES
            },
        )

    @app.post("/internal/speech/transcription")
    def transcribe(request: SpeechWorkerRequest) -> Transcription:
        if request.model != runtime.config.name:
            raise HTTPException(404, "Model is not loaded.")
        if request.language not in {None, "en"}:
            raise HTTPException(400, "This deployment accepts English audio.")
        if not lock.acquire(blocking=False):
            raise HTTPException(503, "Audio worker is busy.")
        try:
            _, wav = decode_media(request.audio.url, {"audio/wav", "audio/x-wav", "audio/wave"})
            return runtime.transcribe(wav)
        except (ValueError, RuntimeError) as error:
            logger.warning("Liquid audio transcription failed (%s)", type(error).__name__)
            raise HTTPException(502, "Audio model could not transcribe the input.") from error
        finally:
            lock.release()

    @app.websocket("/internal/speech/realtime")
    async def realtime(socket: WebSocket) -> None:
        if SPEECH_PROTOCOL not in socket.scope.get("subprotocols", []):
            await socket.close(code=1008)
            return
        await socket.accept(subprotocol=SPEECH_PROTOCOL)
        held = False
        try:
            start = WorkerStart.model_validate_json(await asyncio.wait_for(socket.receive_text(), 5))
            if (start.model != runtime.config.name or start.capability not in SESSION_CAPABILITIES
                or (start.system_prompt is not None and start.capability != Capability.SPOKEN_REPLY)):
                await socket.close(code=1008)
                return
            held = lock.acquire(blocking=False)
            if not held:
                await socket.close(code=1013)
                return
            turn = TurnInput(start.capability, runtime.config.audio_seconds * PCM_RATE * 2, start.system_prompt)
            await socket.send_json({"type": "ready"})
            while (data := turn.push(await socket.receive_text())) is None:
                pass
            await _generate(socket, runtime, start.capability, data)
        except WebSocketDisconnect:
            return
        except (TimeoutError, ValueError):
            await socket.close(code=1008)
        except RuntimeError as error:
            logger.warning("Liquid audio generation failed (%s)", type(error).__name__)
            await socket.close(code=1011)
        finally:
            if held:
                lock.release()

    return app
