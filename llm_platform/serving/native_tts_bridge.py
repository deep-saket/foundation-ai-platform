"""Translate private native TTS streams into the shared Speech Lab protocol."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator, Generator, Iterator
from contextlib import asynccontextmanager, suppress
from hashlib import sha256
from pathlib import Path
from threading import Event
from typing import Literal
from uuid import uuid4

import httpx
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, HttpUrl

from llm_platform.schemas.enums import Capability
from llm_platform.schemas.realtime_speech import PCM_RATE, SPEECH_PROTOCOL, WorkerStart
from llm_platform.schemas.speech import SpeechWorkerHealth
from llm_platform.serving.speech_cpu import stream_tts
from llm_platform.utils.config_loader import ConfigLoader


class NativeTTSConfig(BaseModel):
    """Pin a native model, its private endpoint, and optional voice assets."""

    name: str
    source: str
    revision: str
    origin: HttpUrl
    protocol: Literal["omni", "moss"]
    reference_path: Path | None = None
    reference_sha256: str | None = None
    reference_text: str | None = None


class NativeTTSCatalog(BaseModel):
    """Keep native synthesis routing separate from the public gateway."""

    models: list[NativeTTSConfig]
    enabled: list[str]

    @classmethod
    def load(cls) -> NativeTTSCatalog:
        return ConfigLoader("FOUNDATION_NATIVE_TTS").load("configs/deployments/speech-native-tts.yaml", cls)


class NativeTTSRuntime:
    """Use a single, operator-selected voice; clients provide only text."""

    def __init__(self, config: NativeTTSConfig) -> None:
        self.config = config
        self.reference: str | None = None
        if config.protocol == "omni":
            if not config.reference_path or not config.reference_text:
                raise ValueError("Omni TTS requires an operator-configured reference and transcript.")
            data = config.reference_path.read_bytes()
            if len(data) > 1024 * 1024 or sha256(data).hexdigest() != config.reference_sha256:
                raise ValueError("The voice reference exceeds its size limit or has an invalid checksum.")
            self.reference = f"data:audio/wav;base64,{base64.b64encode(data).decode()}"

    def synthesize(self, text: str, cancelled: Event) -> Generator[bytes]:
        """Yield PCM16LE at 16 kHz without buffering the complete response."""
        with httpx.Client(base_url=str(self.config.origin), timeout=45.0, trust_env=False) as client:
            if self.config.protocol == "moss":
                yield from self._moss(client, text, cancelled)
            else:
                yield from self._omni(client, text, cancelled)

    def _moss(self, client: httpx.Client, text: str, cancelled: Event) -> Generator[bytes]:
        session = str(uuid4())
        params = {"session_id": session}
        client.post("/tts/session/start", json=params).raise_for_status()
        try:
            client.post("/tts/session/push", json={**params, "text": text, "is_final": True}).raise_for_status()
            with client.stream("GET", f"/tts/session/{session}/audio") as response:
                response.raise_for_status()
                if tuple(response.headers.get(key) for key in ("X-Audio-Codec", "X-Audio-Sample-Rate", "X-Audio-Channels")) != (
                    "pcm_s16le", str(PCM_RATE), "1",
                ):
                    raise ValueError("MOSS did not return the configured PCM format.")
                yield from self._pcm(response.iter_bytes(), cancelled)
        finally:
            with suppress(httpx.HTTPError):
                client.post("/tts/session/close", json=params, timeout=3).raise_for_status()

    def _omni(self, client: httpx.Client, text: str, cancelled: Event) -> Generator[bytes]:
        import av
        import numpy as np

        payload = {"model": self.config.source, "input": text, "ref_audio": self.reference,
                   "ref_text": self.config.reference_text, "stream": True,
                   "stream_format": "audio", "response_format": "pcm"}
        resampler = av.AudioResampler(format="s16", layout="mono", rate=PCM_RATE)
        with client.stream("POST", "/v1/audio/speech", json=payload) as response:
            response.raise_for_status()
            if "json" in response.headers.get("content-type", ""):
                raise ValueError("Omni did not return a PCM stream.")
            for pcm in self._pcm(response.iter_bytes(), cancelled):
                frame = av.AudioFrame.from_ndarray(np.frombuffer(pcm, dtype="<i2").reshape(1, -1),
                                                   format="s16", layout="mono")
                frame.sample_rate = 24000
                for output in resampler.resample(frame):
                    yield output.to_ndarray().astype("<i2", copy=False).tobytes()
            if not cancelled.is_set():
                for output in resampler.resample(None):
                    yield output.to_ndarray().astype("<i2", copy=False).tobytes()

    @staticmethod
    def _pcm(chunks: Iterator[bytes], cancelled: Event) -> Generator[bytes]:
        """Align transport chunks to sample boundaries and reject truncated samples."""
        tail = b""
        for chunk in chunks:
            if cancelled.is_set():
                return
            data = tail + chunk
            size = len(data) & ~1
            if size:
                yield data[:size]
            tail = data[size:]
        if tail:
            raise ValueError("The PCM stream ended mid-sample.")


def create_app() -> FastAPI:
    """Expose native model names and pass requests through the private worker API."""
    runtimes: dict[str, NativeTTSRuntime] = {}
    active: dict[str, asyncio.Lock] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        config = NativeTTSCatalog.load()
        entries = {model.name: model for model in config.models}
        for name in config.enabled:
            runtimes[name] = NativeTTSRuntime(entries[name])
            active[name] = asyncio.Lock()
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    async def health() -> SpeechWorkerHealth:
        models: dict[str, str | list[str]] = {}
        async with httpx.AsyncClient(timeout=1.0, trust_env=False) as client:
            for name, runtime in runtimes.items():
                try:
                    (await client.get(f"{str(runtime.config.origin).rstrip('/')}/health")).raise_for_status()
                    models[name] = [Capability.STREAMING_TTS]
                except httpx.HTTPError:
                    continue
        return SpeechWorkerHealth(status="ready", realtime_protocol="foundation.speech.v1", models=models)

    @app.websocket("/internal/speech/realtime")
    async def realtime(socket: WebSocket) -> None:
        if SPEECH_PROTOCOL not in socket.scope.get("subprotocols", []):
            await socket.close(code=1008)
            return
        await socket.accept(subprotocol=SPEECH_PROTOCOL)
        try:
            start = WorkerStart.model_validate_json(await asyncio.wait_for(socket.receive_text(), 5))
            if start.model not in runtimes or start.capability != Capability.STREAMING_TTS:
                await socket.close(code=1008)
                return
            lock = active[start.model]
            if lock.locked():
                await socket.close(code=1013)
                return
            async with lock:
                await socket.send_json({"type": "ready"})
                await stream_tts(socket, runtimes[start.model].synthesize)
            await socket.close()
        except WebSocketDisconnect:
            return
        except (TimeoutError, ValueError, asyncio.QueueFull):
            await socket.close(code=1008)
        except httpx.HTTPError:
            await socket.close(code=1011)
    return app
