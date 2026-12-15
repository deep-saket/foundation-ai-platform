"""Optional native CPU adapters for the DGX speech candidate worker."""

from __future__ import annotations

import asyncio
import base64
import io
from collections.abc import AsyncIterator, Callable, Generator
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Event, Lock
from typing import TYPE_CHECKING, Any, Literal

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from llm_platform.schemas.enums import Capability
from llm_platform.schemas.modalities import decode_media
from llm_platform.schemas.realtime_speech import (
    INPUT_EVENTS,
    PCM_RATE,
    SPEECH_PROTOCOL,
    AudioChunk,
    SpeechEvent,
    TurnEvent,
    WorkerStart,
)
from llm_platform.schemas.speech import (
    SpeechInterval,
    SpeechWorkerHealth,
    SpeechWorkerRequest,
    VoiceActivity,
)
from llm_platform.utils.config_loader import ConfigLoader

if TYPE_CHECKING:
    from numpy.typing import NDArray

VAD_TASKS = (Capability.VOICE_ACTIVITY_DETECTION, Capability.STREAMING_VAD)
TTS_TASKS = (Capability.LOW_LATENCY_TTS, Capability.STREAMING_TTS)
CATALOG = "configs/deployments/speech-cpu-candidates.yaml"


class CPUModel(BaseModel):
    """A native model identity and the parameters for its private worker."""

    name: str
    version: str
    family: str
    adapter: Literal["firered", "ten", "pocket", "livekit"]
    source: str | None = None
    threshold: float = Field(default=0.5, gt=0, lt=1)
    voice: str = "alba"

    @property
    def capabilities(self) -> tuple[Capability, ...]:
        if self.adapter == "livekit":
            return (Capability.TURN_COMPLETION,)
        return TTS_TASKS if self.adapter == "pocket" else VAD_TASKS


class CPUCatalog(BaseModel):
    """Catalog shared by the worker and the registry enrollment script."""

    models: list[CPUModel]

    @classmethod
    def load(cls) -> CPUCatalog:
        return ConfigLoader("FOUNDATION_CPU_SPEECH").load(CATALOG, cls)


class FireRedSession:
    """Translate FireRed frame transitions to sample-clock events."""

    def __init__(self, native) -> None:
        self._native = native
        self._native.reset()
        self._pending = bytearray()
        self._samples = 0
        self._start: float | None = None

    def push(self, pcm: bytes) -> list[SpeechEvent]:
        import numpy as np
        import torch

        self._pending.extend(pcm)
        self._samples += len(pcm) // 2
        # The native frontend needs one 25 ms window before it emits features.
        if len(self._pending) < 1280:
            return []
        chunk = bytes(self._pending)
        self._pending.clear()
        events = []
        with torch.inference_mode():
            for frame in self._native.detect_chunk(np.frombuffer(chunk, dtype="<i2")):
                if frame.is_speech_start and self._start is None:
                    self._start = max(0, frame.speech_start_frame - 1) / 100
                    events.append(SpeechEvent(type="speech", state="started", offset_seconds=self._start))
                if frame.is_speech_end and self._start is not None:
                    end = max(self._start, (frame.speech_end_frame - 1) / 100)
                    events.append(SpeechEvent(type="speech", state="ended", offset_seconds=end))
                    self._start = None
        return events

    def finish(self) -> list[SpeechEvent]:
        if self._start is None:
            return []
        return [SpeechEvent(type="speech", state="ended", offset_seconds=self._samples / PCM_RATE)]


class TENSession:
    """Maintain the native detector and a 16 ms frame buffer per caller."""

    def __init__(self, threshold: float) -> None:
        from ten_vad import TenVad

        self._native = TenVad(hop_size=256, threshold=threshold)
        self._pending = bytearray()
        self._offset = 0
        self._voiced = False
        self._silent_frames = 0

    def push(self, pcm: bytes) -> list[SpeechEvent]:
        import numpy as np

        self._pending.extend(pcm)
        events = []
        while len(self._pending) >= 512:
            frame = np.frombuffer(bytes(self._pending[:512]), dtype="<i2").copy()
            del self._pending[:512]
            probability, voiced = self._native.process(frame)
            if probability >= 0 and voiced:
                self._silent_frames = 0
                if not self._voiced:
                    self._voiced = True
                    events.append(SpeechEvent(type="speech", state="started", offset_seconds=self._offset / PCM_RATE))
            elif self._voiced:
                self._silent_frames += 1
                if self._silent_frames >= 12:
                    self._voiced = False
                    end = (self._offset - 11 * 256) / PCM_RATE
                    events.append(SpeechEvent(type="speech", state="ended", offset_seconds=end))
            self._offset += 256
        return events

    def finish(self) -> list[SpeechEvent]:
        if not self._voiced:
            return []
        end = (self._offset + len(self._pending) // 2) / PCM_RATE
        return [SpeechEvent(type="speech", state="ended", offset_seconds=end)]


class CPUWorker:
    """Load the configured candidate models and hold native resources."""

    def __init__(self, catalog: CPUCatalog) -> None:
        self.models = {entry.name: entry for entry in catalog.models}
        self.native: dict[str, Any] = {}
        self.locks = {name: Lock() for name in self.models}
        for entry in catalog.models:
            self.native[entry.name] = self._load(entry)

    @staticmethod
    def _load(entry: CPUModel):
        if entry.adapter == "firered":
            from fireredvad import FireRedStreamVad, FireRedStreamVadConfig
            from huggingface_hub import snapshot_download

            snapshot = snapshot_download(entry.source, revision=entry.version, allow_patterns=["Stream-VAD/*"])
            return FireRedStreamVad.from_pretrained(
                str(Path(snapshot) / "Stream-VAD"), FireRedStreamVadConfig(speech_threshold=entry.threshold)
            )
        if entry.adapter == "ten":
            TENSession(entry.threshold)
            return None
        if entry.adapter == "livekit":
            from livekit.local_inference import EOT

            return EOT()
        from pocket_tts import TTSModel

        model = TTSModel.load_model()
        return model, model.get_state_for_audio_prompt(entry.voice)

    def vad(self, entry: CPUModel) -> FireRedSession | TENSession:
        if entry.adapter == "firered":
            return FireRedSession(self.native[entry.name])
        return TENSession(entry.threshold)

    @staticmethod
    def _pcm(request: SpeechWorkerRequest) -> NDArray:
        import av
        import numpy as np

        _, data = decode_media(request.audio.url, {"audio/wav", "audio/x-wav", "audio/wave"})
        resampler = av.AudioResampler(format="s16", layout="mono", rate=PCM_RATE)
        try:
            with av.open(io.BytesIO(data), mode="r") as container:
                frames = [output.to_ndarray().ravel() for frame in container.decode(audio=0)
                          for output in resampler.resample(frame)]
                frames.extend(output.to_ndarray().ravel() for output in resampler.resample(None))
        except (av.FFmpegError, ValueError) as error:
            raise HTTPException(400, "The WAV audio could not be decoded.") from error
        return np.concatenate(frames).astype("<i2", copy=False) if frames else np.empty(0, dtype="<i2")

    def detect(self, entry: CPUModel, request: SpeechWorkerRequest) -> VoiceActivity:
        pcm = self._pcm(request)
        lock = self.locks[entry.name]
        if not lock.acquire(blocking=False):
            raise HTTPException(503, "Detector is busy.")
        try:
            vad = self.vad(entry)
            events = vad.push(pcm.tobytes()) + vad.finish()
        finally:
            lock.release()
        segments = []
        start = None
        for event in events:
            if event.state == "started":
                start = event.offset_seconds
            elif start is not None:
                end = min(event.offset_seconds, len(pcm) / PCM_RATE)
                if end > start:
                    segments.append(SpeechInterval(start=start, end=end))
                start = None
        return VoiceActivity(segments=segments)

    def synthesize(self, entry: CPUModel, text: str, cancelled: Event) -> Generator[bytes]:
        import av
        import numpy as np

        model, voice = self.native[entry.name]
        resampler = av.AudioResampler(format="s16", layout="mono", rate=PCM_RATE)
        for raw in model.generate_audio_stream(voice, text, max_tokens=384, stop=cancelled):
            data = raw.detach().cpu().float().numpy().reshape(1, -1).astype(np.float32, copy=False)
            frame = av.AudioFrame.from_ndarray(data, format="flt", layout="mono")
            frame.sample_rate = model.sample_rate
            for output in resampler.resample(frame):
                yield output.to_ndarray().astype("<i2", copy=False).tobytes()
        if not cancelled.is_set():
            for output in resampler.resample(None):
                yield output.to_ndarray().astype("<i2", copy=False).tobytes()


async def stream_tts(socket: WebSocket, synthesize: Callable[[str, Event], Generator[bytes]]) -> None:
    """Stream ordered utterances with a bounded queue and interrupt control."""
    pending: asyncio.Queue[str | None] = asyncio.Queue(maxsize=4)
    cancelled = Event()

    async def generate() -> None:
        while (text := await pending.get()) is not None:
            cancelled.clear()
            generator = synthesize(text, cancelled)
            try:
                while (pcm := await run_in_threadpool(next, generator, None)) is not None:
                    if cancelled.is_set():
                        break
                    for start in range(0, len(pcm), 1280):
                        if cancelled.is_set():
                            break
                        chunk = AudioChunk(type="audio_output", data=base64.b64encode(pcm[start:start + 1280]).decode())
                        await socket.send_text(chunk.model_dump_json(exclude_none=True))
            finally:
                cancelled.set()
                generator.close()
        await socket.send_json({"type": "done"})

    async def receive() -> None:
        while True:
            message = INPUT_EVENTS.validate_json(await socket.receive_text())
            if message.type == "text":
                pending.put_nowait(message.text)
            elif message.type == "interrupt":
                cancelled.set()
                while not pending.empty():
                    item = pending.get_nowait()
                    if item is None:
                        pending.put_nowait(None)
                        break
            elif message.type == "end_input":
                await pending.put(None)
                # Keep receiving interruption and disconnect events during flush.

    running, receiving = asyncio.create_task(generate()), asyncio.create_task(receive())
    try:
        done, _ = await asyncio.wait((running, receiving), return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        cancelled.set()
        receiving.cancel()
        # Let the native generator see its cancellation flag before closing it.
        if not running.done():
            # Draining queued input avoids starting a second synthesis on departure.
            while not pending.empty():
                pending.get_nowait()
            pending.put_nowait(None)
        await asyncio.gather(running, receiving, return_exceptions=True)


async def _turn(socket: WebSocket, worker: CPUWorker, entry: CPUModel) -> None:
    """Score the acoustic tail at bounded intervals and again on end input."""
    import numpy as np
    from livekit.local_inference import EOT_MAX_SAMPLES

    model = worker.native[entry.name]
    pcm = bytearray()
    total = scored = 0
    while True:
        event = INPUT_EVENTS.validate_json(await socket.receive_text())
        if event.type == "audio":
            chunk = base64.b64decode(event.data)
            total += len(chunk) // 2
            pcm.extend(chunk)
            del pcm[:max(0, len(pcm) - EOT_MAX_SAMPLES * 2)]
        end = event.type == "end_input"
        if pcm and (total - scored >= PCM_RATE // 4 or (end and total > scored)):
            samples = np.frombuffer(bytes(pcm), dtype="<i2").copy()
            score = float(await run_in_threadpool(model.predict, samples, turn_samples=total))
            signal = TurnEvent(type="turn", state="complete" if score >= entry.threshold else "continue",
                               confidence=score if score >= entry.threshold else 1 - score)
            await socket.send_text(signal.model_dump_json())
            scored = total
        if end:
            await socket.send_json({"type": "done"})
            return


def create_app() -> FastAPI:
    """Serve only the private worker API; native dependencies load at startup."""
    worker: CPUWorker

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        nonlocal worker
        worker = CPUWorker(CPUCatalog.load())
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    def health() -> SpeechWorkerHealth:
        return SpeechWorkerHealth(status="ready", realtime_protocol="foundation.speech.v1",
                                  models={name: list(entry.capabilities) for name, entry in worker.models.items()})

    @app.post("/internal/speech/voice_activity_detection")
    def detect(request: SpeechWorkerRequest) -> VoiceActivity:
        entry = worker.models.get(request.model)
        if not entry or Capability.VOICE_ACTIVITY_DETECTION not in entry.capabilities:
            raise HTTPException(404, "Detector not found.")
        return worker.detect(entry, request)

    @app.websocket("/internal/speech/realtime")
    async def realtime(socket: WebSocket) -> None:
        if SPEECH_PROTOCOL not in socket.scope.get("subprotocols", []):
            await socket.close(code=1008)
            return
        await socket.accept(subprotocol=SPEECH_PROTOCOL)
        lock = None
        try:
            start = WorkerStart.model_validate_json(await asyncio.wait_for(socket.receive_text(), 5))
            entry = worker.models.get(start.model)
            if (
                not entry
                or start.capability == Capability.VOICE_ACTIVITY_DETECTION
                or start.capability not in entry.capabilities
            ):
                await socket.close(code=1008)
                return
            candidate_lock = worker.locks[entry.name]
            if not candidate_lock.acquire(blocking=False):
                await socket.close(code=1013)
                return
            lock = candidate_lock
            await socket.send_json({"type": "ready"})
            if start.capability in TTS_TASKS:
                await stream_tts(socket, lambda text, cancelled: worker.synthesize(entry, text, cancelled))
            elif start.capability == Capability.TURN_COMPLETION:
                await _turn(socket, worker, entry)
            else:
                vad = worker.vad(entry)
                while True:
                    packet = INPUT_EVENTS.validate_json(await socket.receive_text())
                    if packet.type == "end_input":
                        for event in vad.finish():
                            await socket.send_text(event.model_dump_json())
                        await socket.send_json({"type": "done"})
                        break
                    if packet.type == "audio":
                        for event in await run_in_threadpool(vad.push, base64.b64decode(packet.data)):
                            await socket.send_text(event.model_dump_json())
            await socket.close()
        except WebSocketDisconnect:
            return
        except (ValidationError, TimeoutError, asyncio.QueueFull):
            await socket.close(code=1008)
        finally:
            if lock:
                lock.release()
    return app
