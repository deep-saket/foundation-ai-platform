"""Private HTTP adapter for platform speech workers."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import TypeVar
from urllib.parse import urlsplit, urlunsplit

import httpx
from pydantic import BaseModel
from pydantic import ValidationError as SchemaError
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import WebSocketException
from websockets.typing import Subprotocol

from llm_platform.interfaces.speech_server import ISpeechServer, ISpeechSession
from llm_platform.schemas.config import SpeechBackendConfig
from llm_platform.schemas.enums import Capability, EngineType
from llm_platform.schemas.realtime_speech import (
    MAX_EVENT_BYTES,
    REALTIME_PROFILES,
    SPEECH_PROTOCOL,
    WorkerReady,
)
from llm_platform.schemas.registry import (
    DeploymentCreateRequest,
    DeploymentRecord,
    ModelRecord,
)
from llm_platform.schemas.runtime_metadata import LFMDeclaration
from llm_platform.schemas.speech import (
    SPEECH_OUTPUTS,
    SpeechRequest,
    SpeechWorkerHealth,
    Transcription,
    TranscriptionRequest,
    VoiceActivity,
)
from llm_platform.utils.errors import BackendError, ValidationError

T = TypeVar("T", bound=BaseModel)


class SpeechWebSocket(ISpeechSession):
    """Adapt the WebSocket client to the model-server session boundary."""

    def __init__(self, connection: ClientConnection) -> None:
        self._connection = connection

    async def send(self, message: str) -> None:
        await self._connection.send(message)

    async def receive(self) -> str | bytes:
        return await self._connection.recv()


class SpeechHTTPModelServer(ISpeechServer):
    """Dispatch to the configured worker origin, never to a request URL."""

    def __init__(self, config: SpeechBackendConfig, transport: httpx.BaseTransport | None = None) -> None:
        urls = [str(url) for url in config.worker_urls]
        if config.base_url:
            urls.append(config.base_url)
        self._origins = frozenset(url.rstrip("/") for url in urls)
        self._timeout = config.request_timeout_seconds
        self._transport = transport

    def deploy(self, model: ModelRecord, request: DeploymentCreateRequest) -> DeploymentRecord:
        origin = request.endpoint.rstrip("/")
        if origin not in self._origins:
            raise ValidationError("Speech deployments must use the configured private worker endpoint.")
        profiles = {**{cap: ({"audio"}, output) for cap, output in SPEECH_OUTPUTS.items()}, **REALTIME_PROFILES}
        if not model.capabilities or any(cap not in profiles for cap in model.capabilities):
            raise ValidationError("Speech models must declare supported speech capabilities.")
        capabilities = {Capability(cap) for cap in model.capabilities}
        health = self._call(origin, SpeechWorkerHealth, lambda client: client.get("/health"))
        advertised = health.models.get(model.name, [])
        if not capabilities <= set([advertised] if isinstance(advertised, str) else advertised):
            raise ValidationError("The worker does not advertise this model and speech capability.")
        if capabilities.intersection(REALTIME_PROFILES) and health.realtime_protocol != SPEECH_PROTOCOL:
            raise ValidationError("This worker does not advertise the required realtime speech protocol.")
        return DeploymentRecord(
            model_id=model.id,
            endpoint=origin,
            engine=EngineType.SPEECH_HTTP,
            metadata={
                "remote_model_name": model.name,
                "is_permanent": True,
                "placement": request.placement,
                "modalities": {
                    "inputs": sorted({tuple(sorted(profiles[cap][0])) for cap in capabilities}),
                    "outputs": sorted({profiles[cap][1] for cap in capabilities}),
                },
            },
        )

    def runtime_metadata(self, deployment: DeploymentRecord) -> LFMDeclaration | None:
        """Probe only the configured worker; missing support never implies defaults."""
        try:
            origin, model = self._binding(deployment)
            with httpx.Client(base_url=origin, timeout=min(self._timeout, 3), trust_env=False,
                              transport=self._transport) as client:
                response = client.get("/internal/speech/runtime-metadata", params={"model": model})
                response.raise_for_status()
                declaration = LFMDeclaration.model_validate(response.json())
                if "protocol" not in declaration.model_fields_set or declaration.model != model:
                    return None
                return declaration
        except (BackendError, httpx.HTTPError, ValueError):
            return None

    def detect(self, deployment: DeploymentRecord, request: SpeechRequest) -> VoiceActivity:
        return self._infer(deployment, request, Capability.VOICE_ACTIVITY_DETECTION, VoiceActivity)

    def transcribe(self, deployment: DeploymentRecord, request: TranscriptionRequest) -> Transcription:
        return self._infer(deployment, request, Capability.TRANSCRIPTION, Transcription, language=request.language)

    def _infer(
        self,
        deployment: DeploymentRecord,
        request: SpeechRequest,
        capability: Capability,
        response_type: type[T],
        language: str | None = None,
    ) -> T:
        origin, remote_model = self._binding(deployment)
        return self._call(
            origin, response_type, lambda client: client.post(f"/internal/speech/{capability}", json={
                "model": remote_model, "audio": request.audio.model_dump(), "language": language,
            }),
        )

    def _binding(self, deployment: DeploymentRecord) -> tuple[str, str]:
        origin = deployment.endpoint.rstrip("/")
        if origin not in self._origins:
            raise BackendError("The speech worker binding no longer matches configuration.")
        remote_model = deployment.metadata.get("remote_model_name")
        if not isinstance(remote_model, str) or not remote_model:
            raise BackendError("The speech deployment is missing a worker model binding.")
        return origin, remote_model

    @asynccontextmanager
    async def session(
        self, deployment: DeploymentRecord, capability: Capability, *, system_prompt: str | None = None
    ) -> AsyncIterator[ISpeechSession]:
        """Open a bounded, direct connection to the configured worker."""
        origin, model = self._binding(deployment)
        uri = urlsplit(origin)
        target = urlunsplit(("wss" if uri.scheme == "https" else "ws", uri.netloc,
                             uri.path.rstrip("/") + "/internal/speech/realtime", "", ""))
        try:
            async with connect(
                target, subprotocols=[Subprotocol(SPEECH_PROTOCOL)], proxy=None, max_size=MAX_EVENT_BYTES,
                open_timeout=min(self._timeout, 10), close_timeout=2, max_queue=8, compression=None,
            ) as connection:
                if connection.subprotocol != SPEECH_PROTOCOL:
                    raise BackendError("The worker did not negotiate the realtime protocol.")
                await connection.send(json.dumps({
                    "type": "start", "model": model, "capability": capability,
                    **({"system_prompt": system_prompt} if system_prompt is not None else {}),
                }))
                async with asyncio.timeout(min(self._timeout, 10)):
                    WorkerReady.model_validate_json(await connection.recv())
                yield SpeechWebSocket(connection)
        except (OSError, TimeoutError, WebSocketException, SchemaError) as error:
            raise BackendError("The realtime speech worker disconnected or is unavailable.") from error

    def _call(self, origin: str, response_type: type[T], call: Callable[[httpx.Client], httpx.Response]) -> T:
        try:
            with httpx.Client(
                base_url=origin, timeout=self._timeout, trust_env=False, transport=self._transport
            ) as client:
                response = call(client)
                if response.status_code == 400:
                    raise ValidationError("The speech worker rejected the audio or language.")
                response.raise_for_status()
                return response_type.model_validate(response.json())
        except (httpx.HTTPError, ValueError) as error:
            raise BackendError("The speech worker is unavailable or returned an invalid response.") from error
