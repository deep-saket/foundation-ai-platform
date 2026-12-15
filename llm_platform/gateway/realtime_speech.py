"""Bounded, authenticated WebSocket bridge for realtime speech workers."""

from __future__ import annotations

import asyncio
import hmac
import os
from time import perf_counter
from uuid import uuid4

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import ValidationError as SchemaError
from starlette.concurrency import run_in_threadpool

from llm_platform.interfaces.speech_server import ISpeechSession
from llm_platform.schemas.enums import Capability
from llm_platform.schemas.realtime_speech import (
    INPUT_EVENTS,
    MAX_EVENT_BYTES,
    OUTPUT_EVENTS,
    OUTPUT_TYPES,
    PCM_RATE,
    REALTIME_PROFILES,
    SPEECH_PROTOCOL,
    AudioChunk,
    SessionStart,
)
from llm_platform.services.speech import SpeechTarget
from llm_platform.utils.errors import BackendError, PlatformError

router = APIRouter(prefix="/v1/audio", tags=["speech"])


class ProtocolError(Exception):
    """A client frame violated the negotiated protocol."""


async def _receive(socket: WebSocket) -> str:
    message = await socket.receive()
    if message["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(message.get("code", 1000))
    raw = message.get("text")
    if not isinstance(raw, str) or len(raw.encode()) > MAX_EVENT_BYTES:
        raise ProtocolError
    return raw


async def _bridge(
    socket: WebSocket, worker: ISpeechSession, capability: Capability, inputs: set[str], output: str
) -> None:
    async def upload() -> None:
        ended = False
        while True:
            try:
                event = INPUT_EVENTS.validate_json(await _receive(socket))
            except SchemaError as error:
                raise ProtocolError from error
            if (
                event.type == "audio_output"
                or (event.type in {"audio", "text"} and (event.type not in inputs or ended))
                or (event.type == "end_input" and ended)
                or (isinstance(event, AudioChunk) and event.track == "assistant" and (
                    capability != Capability.TURN_PROJECTION or event.offset_samples is None
                ))
            ):
                raise ProtocolError
            ended |= event.type == "end_input"
            await worker.send(event.model_dump_json(exclude_none=True))

    async def download() -> None:
        while True:
            raw = await worker.receive()
            if not isinstance(raw, str) or len(raw.encode()) > MAX_EVENT_BYTES:
                raise BackendError("The worker returned an oversized or non-text event.")
            try:
                event = OUTPUT_EVENTS.validate_json(raw)
            except SchemaError as error:
                raise BackendError("The worker returned an invalid realtime speech event.") from error
            if event.type != "done" and event.type not in OUTPUT_TYPES[output]:
                raise BackendError("The worker output does not match the selected speech capability.")
            await socket.send_text(event.model_dump_json(exclude_none=True))
            if event.type == "done":
                return

    upload_task, download_task = asyncio.create_task(upload()), asyncio.create_task(download())
    tasks = (upload_task, download_task)
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@router.websocket("/realtime")
async def realtime(socket: WebSocket) -> None:
    """Route one authenticated session; never replay a live stream on failure."""
    app = socket.app.state.platform_application
    origin = socket.headers.get("origin")
    same_origin = f"{'https' if socket.url.scheme == 'wss' else 'http'}://{socket.url.netloc}"
    if (
        SPEECH_PROTOCOL not in socket.scope.get("subprotocols", [])
        or (origin and origin != same_origin and origin not in app.config.gateway.cors_allowed_origins)
    ):
        await socket.close(code=1008)
        return
    await socket.accept(subprotocol=SPEECH_PROTOCOL)
    service = app.speech_service
    config = app.config.serving.speech
    target: SpeechTarget | None = None
    attended = False
    ticket = False
    request_id = str(uuid4())
    started = perf_counter()
    failure = None
    try:
        try:
            start = SessionStart.model_validate_json(await asyncio.wait_for(_receive(socket), 5))
        except SchemaError as error:
            raise ProtocolError from error
        expected = os.getenv(app.config.gateway.api_key_env, "")
        if not hmac.compare_digest(start.api_key.encode(), expected.encode()):
            await socket.close(code=1008, reason="Invalid gateway API key.")
            return
        profile = REALTIME_PROFILES.get(start.capability)
        if profile is None:
            raise ProtocolError
        if socket.app.state.realtime_sessions >= config.max_sessions:
            await socket.close(code=1013, reason="Speech gateway at session capacity.")
            return
        socket.app.state.realtime_sessions += 1
        ticket = True
        selected = await run_in_threadpool(service.realtime_target, start.capability, start.deployment_id)
        target = selected
        controls = False
        if expected and start.capability == Capability.SPOKEN_REPLY:
            declaration = await run_in_threadpool(service.runtime_metadata, selected.deployment)
            controls = bool(declaration and declaration.spoken_reply_controls
                            and start.capability in declaration.operations)
        if start.system_prompt is not None and not controls:
            raise ProtocolError
        await run_in_threadpool(service.begin, selected)
        attended = True
        async with asyncio.timeout(config.session_timeout_seconds):
            options = {"system_prompt": start.system_prompt} if start.system_prompt is not None else {}
            async with service.session(selected, start.capability, **options) as worker:
                await socket.send_json({
                    "type": "ready", "request_id": request_id, "deployment_id": selected.deployment.deployment_id,
                    "sample_rate": PCM_RATE,
                    **({"supports_custom_system_prompt": controls, "supports_text_input": controls,
                        "system_prompt_source": "session" if start.system_prompt is not None else "worker_default"}
                       if start.capability == Capability.SPOKEN_REPLY else {}),
                })
                inputs, output = profile
                await _bridge(socket, worker, start.capability, inputs | {"text"} if controls else inputs, output)
        await socket.close(code=1000)
    except WebSocketDisconnect:
        return
    except (ProtocolError, TimeoutError, PlatformError) as error:
        failure = type(error).__name__
        backend = isinstance(error, BackendError)
        await socket.close(code=1011 if backend else 1008, reason=(
            "Realtime worker unavailable." if backend else
            str(error)[:100] if isinstance(error, PlatformError) else
            "Invalid event or session expired."
        ))
    finally:
        if ticket:
            socket.app.state.realtime_sessions -= 1
        if attended and target:
            await run_in_threadpool(service.finish, target, request_id, started, failure)
