"""Private streaming Qwen3-TTS adapter using a fixed, built-in voice preset."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Generator
from contextlib import asynccontextmanager
from threading import Event
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from llm_platform.schemas.enums import Capability
from llm_platform.schemas.realtime_speech import PCM_RATE, SPEECH_PROTOCOL, WorkerStart
from llm_platform.schemas.speech import SpeechWorkerHealth
from llm_platform.serving.speech_cpu import stream_tts
from llm_platform.utils.config_loader import ConfigLoader

CAPABILITIES = [Capability.STREAMING_TTS, Capability.LOW_LATENCY_TTS]


class QwenTTSConfig(BaseModel):
    """Pinned model and operator-selected voice and language."""

    name: str
    source: str
    revision: str
    speaker: str
    language: str
    chunk_size: int = Field(default=8, ge=1, le=32)

    @classmethod
    def load(cls) -> QwenTTSConfig:
        return ConfigLoader("FOUNDATION_QWEN_TTS").load("configs/deployments/speech-qwen-tts.yaml", cls)


class QwenTTSRuntime:
    """Generate incremental audio on CUDA and resample to the gateway format."""

    def __init__(self, config: QwenTTSConfig) -> None:
        from faster_qwen3_tts import FasterQwen3TTS
        from huggingface_hub import snapshot_download

        self.config = config
        snapshot = snapshot_download(config.source, revision=config.revision)
        self.model: Any = FasterQwen3TTS.from_pretrained(snapshot, max_seq_len=1024)

    def synthesize(self, text: str, cancelled: Event) -> Generator[bytes]:
        """Yield PCM in generation order and stop between native audio chunks."""
        import av
        import numpy as np

        resampler = av.AudioResampler(format="s16", layout="mono", rate=PCM_RATE)
        for chunk, rate, _ in self.model.generate_custom_voice_streaming(
            text=text, speaker=self.config.speaker, language=self.config.language,
            chunk_size=self.config.chunk_size, max_new_tokens=512, do_sample=False,
        ):
            if cancelled.is_set():
                return
            frame = av.AudioFrame.from_ndarray(np.asarray(chunk, dtype=np.float32).reshape(1, -1),
                                               format="flt", layout="mono")
            frame.sample_rate = rate
            for output in resampler.resample(frame):
                yield output.to_ndarray().astype("<i2", copy=False).tobytes()
        for output in resampler.resample(None):
            yield output.to_ndarray().astype("<i2", copy=False).tobytes()


def create_app() -> FastAPI:
    """Expose the model only through the private worker contract."""
    runtime: QwenTTSRuntime
    lock = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        nonlocal runtime
        runtime = QwenTTSRuntime(QwenTTSConfig.load())
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    def health() -> SpeechWorkerHealth:
        return SpeechWorkerHealth(status="ready", realtime_protocol="foundation.speech.v1",
                                  models={runtime.config.name: [str(item) for item in CAPABILITIES]})

    @app.websocket("/internal/speech/realtime")
    async def realtime(socket: WebSocket) -> None:
        if SPEECH_PROTOCOL not in socket.scope.get("subprotocols", []):
            await socket.close(code=1008)
            return
        await socket.accept(subprotocol=SPEECH_PROTOCOL)
        try:
            start = WorkerStart.model_validate_json(await asyncio.wait_for(socket.receive_text(), 5))
            if start.model != runtime.config.name or start.capability not in CAPABILITIES:
                await socket.close(code=1008)
                return
            if lock.locked():
                await socket.close(code=1013)
                return
            async with lock:
                await socket.send_json({"type": "ready"})
                await stream_tts(socket, runtime.synthesize)
            await socket.close()
        except WebSocketDisconnect:
            return
        except (ValueError, TimeoutError, asyncio.QueueFull):
            await socket.close(code=1008)
    return app
