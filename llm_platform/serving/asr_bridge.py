"""Adapt native streaming-ASR workers to the platform speech protocol."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

import httpx
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import AnyHttpUrl, BaseModel, Field
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import WebSocketException

from llm_platform.schemas.enums import Capability
from llm_platform.schemas.modalities import decode_media
from llm_platform.schemas.realtime_speech import (
    INPUT_EVENTS,
    PCM_RATE,
    SPEECH_PROTOCOL,
    TranscriptEvent,
    WorkerStart,
)
from llm_platform.schemas.speech import (
    SpeechWorkerHealth,
    SpeechWorkerRequest,
    Transcription,
)
from llm_platform.utils.config_loader import ConfigLoader

CATALOG = "configs/deployments/speech-native-asr.yaml"


class NativeASRModel(BaseModel):
    """Pinned identity and private binding for a native runtime process."""

    id: str
    name: str
    family: str
    version: str
    origin: AnyHttpUrl
    protocol: Literal["nemo_cpp", "vllm_realtime"]
    native_name: str
    language: str | None = None
    placement: str
    memory_gb: int

    @property
    def capabilities(self) -> list[str]:
        """Return only the operations the worker actually maps."""
        if self.protocol == "nemo_cpp":
            return [Capability.STREAMING_ASR, Capability.TRANSCRIPTION]
        return [Capability.STREAMING_ASR]

    @property
    def socket_url(self) -> str:
        """Build a WS URL from trusted service configuration, not request data."""
        uri = urlsplit(str(self.origin))
        path = "/v1/audio/transcriptions/realtime" if self.protocol == "nemo_cpp" else "/v1/realtime"
        return urlunsplit(("wss" if uri.scheme == "https" else "ws", uri.netloc, path, "", ""))


class ASRCatalog(BaseModel):
    """Runtime definitions plus an explicit list of enabled model IDs."""

    models: list[NativeASRModel]
    model_ids: list[str] = Field(default_factory=list)

    @classmethod
    def load(cls) -> ASRCatalog:
        """Load the configured bindings, with deployment-specific overrides."""
        return ConfigLoader("FOUNDATION_NATIVE_ASR").load(CATALOG, cls)

    def selected(self) -> dict[str, NativeASRModel]:
        """Return enabled models, keyed by their exact registry name."""
        known = {model.id: model for model in self.models}
        return {known[key].name: known[key] for key in self.model_ids}


class NativeProtocolError(RuntimeError):
    """The private runtime rejected a session or produced an invalid event."""


class NativeASRSession:
    """Translate platform input and output while preserving incremental ASR."""

    def __init__(self, binding: NativeASRModel, native: ClientConnection, client: WebSocket):
        self.binding = binding
        self.native = native
        self.client = client
        self.nemo = binding.protocol == "nemo_cpp"
        self.partial = ""

    async def initialize(self) -> None:
        """Set the native model or input format before forwarding audio."""
        async with asyncio.timeout(8):
            if json.loads(await self.native.recv()).get("type") != "session.created":
                raise NativeProtocolError
            if self.nemo:
                await self.send_native({"type": "session.update", "session": {
                    "sample_rate": PCM_RATE, "language": self.binding.language or "en",
                }})
            else:
                await self.send_native({"type": "session.update", "model": self.binding.native_name})
                await self.send_native({"type": "input_audio_buffer.commit"})
            await self.client.send_json({"type": "ready"})

    async def send_native(self, packet: dict) -> None:
        await self.native.send(json.dumps(packet))

    async def upload(self) -> None:
        """Forward audio as it arrives; flush exactly once on end input."""
        ended = False
        while True:
            event = INPUT_EVENTS.validate_json(await self.client.receive_text())
            if event.type == "audio" and not ended:
                if self.nemo:
                    await self.native.send(base64.b64decode(event.data, validate=True))
                else:
                    await self.send_native({"type": "input_audio_buffer.append", "audio": event.data})
            elif event.type == "end_input" and not ended:
                ended = True
                commit = {"type": "input_audio_buffer.commit"} if self.nemo else {
                    "type": "input_audio_buffer.commit", "final": True,
                }
                await self.send_native(commit)
            elif event.type == "interrupt" and not ended and self.nemo:
                self.partial = ""
                await self.send_native({"type": "input_audio_buffer.clear"})
            elif event.type != "interrupt":
                raise NativeProtocolError

    async def download(self) -> None:
        """Emit partial and final transcripts, then end after the native flush."""
        while True:
            event = json.loads(await self.native.recv())
            kind = event.get("type", "")
            if kind == "error":
                raise NativeProtocolError
            if kind.endswith(".delta"):
                delta = event.get("delta")
                if not isinstance(delta, str):
                    raise NativeProtocolError
                self.partial = (self.partial + delta)[-4096:]
                await self.transcript(self.partial, final=False)
            elif kind == "conversation.item.input_audio_transcription.completed":
                await self.transcript(event.get("transcript") or self.partial, final=True)
                self.partial = ""
            elif kind in {"input_audio_buffer.committed", "transcription.done"}:
                if not self.nemo or self.partial:
                    await self.transcript(event.get("text") or self.partial, final=True)
                await self.client.send_json({"type": "done"})
                return

    async def transcript(self, text: str, *, final: bool) -> None:
        if not isinstance(text, str):
            raise NativeProtocolError
        result = TranscriptEvent(type="transcript", text=text[:4096], final=final)
        await self.client.send_text(result.model_dump_json())

    async def run(self) -> None:
        """Relay concurrently, cancelling the other direction on completion."""
        await self.initialize()
        tasks = [asyncio.create_task(self.upload()), asyncio.create_task(self.download())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def create_app() -> FastAPI:
    """Serve private ASR operations without importing native model packages."""
    models = ASRCatalog.load().selected()
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    async def health() -> SpeechWorkerHealth:
        async with httpx.AsyncClient(timeout=2, trust_env=False) as http:
            async def ready(model: NativeASRModel) -> bool:
                try:
                    path = "/ready" if model.protocol == "nemo_cpp" else "/health"
                    return (await http.get(str(model.origin).rstrip("/") + path)).is_success
                except httpx.HTTPError:
                    return False
            result = await asyncio.gather(*(ready(model) for model in models.values()))
        bindings: dict[str, str | list[str]] = {
            model.name: model.capabilities for model, ok in zip(models.values(), result, strict=True) if ok
        }
        if not bindings:
            raise HTTPException(503, "No configured native ASR workers are ready.")
        return SpeechWorkerHealth(status="ready", models=bindings, realtime_protocol="foundation.speech.v1")

    @app.post("/internal/speech/transcription")
    async def transcribe(payload: SpeechWorkerRequest) -> Transcription:
        model = models.get(payload.model)
        if not model or Capability.TRANSCRIPTION not in model.capabilities:
            raise HTTPException(404, "Clip transcription is not configured for this model.")
        if model.language and payload.language and payload.language != model.language:
            raise HTTPException(400, "The requested language is not supported by this deployment.")
        _, wav = decode_media(payload.audio.url, {"audio/wav", "audio/x-wav", "audio/wave"})
        try:
            async with httpx.AsyncClient(base_url=str(model.origin), timeout=30, trust_env=False) as client:
                response = await client.post("/v1/audio/transcriptions", files={"file": ("audio.wav", wav, "audio/wav")},
                                             data={"model": model.native_name, "response_format": "json"})
                response.raise_for_status()
                return Transcription(text=response.json()["text"], language=model.language)
        except (httpx.HTTPError, ValueError, KeyError) as error:
            raise HTTPException(502, "The native clip transcription worker failed.") from error

    @app.websocket("/internal/speech/realtime")
    async def realtime(socket: WebSocket) -> None:
        if SPEECH_PROTOCOL not in socket.scope.get("subprotocols", []):
            await socket.close(code=1008)
            return
        await socket.accept(subprotocol=SPEECH_PROTOCOL)
        try:
            start = WorkerStart.model_validate_json(await asyncio.wait_for(socket.receive_text(), 5))
            binding = models.get(start.model)
            if not binding or start.capability != Capability.STREAMING_ASR:
                await socket.close(code=1008)
                return
            async with connect(binding.socket_url, proxy=None, max_size=128_000, max_queue=8,
                               open_timeout=8, close_timeout=2, compression=None) as native:
                await NativeASRSession(binding, native, socket).run()
            await socket.close()
        except WebSocketDisconnect:
            return
        except (NativeProtocolError, ValueError, OSError, WebSocketException):
            await socket.close(code=1011, reason="The native ASR worker session failed.")

    return app
