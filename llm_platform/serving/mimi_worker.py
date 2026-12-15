"""Kyutai semantic pause prediction and direct PCM full-duplex inference."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from llm_platform.schemas.enums import Capability
from llm_platform.schemas.realtime_speech import (
    INPUT_EVENTS,
    PCM_RATE,
    SPEECH_PROTOCOL,
    AudioChunk,
    TurnEvent,
    WorkerStart,
)
from llm_platform.schemas.speech import SpeechWorkerHealth
from llm_platform.utils.config_loader import ConfigLoader


class MimiModel(BaseModel):
    """A pinned Kyutai checkpoint and capability."""

    name: str
    family: str
    source: str
    revision: str
    capability: Literal[Capability.TURN_PROJECTION, Capability.FULL_DUPLEX_SPEECH]
    device: Literal["cpu", "cuda"]
    pause_threshold: float = Field(default=0.5, gt=0, lt=1)


class MimiCatalog(BaseModel):
    """Load only explicitly enabled private models."""

    models: list[MimiModel]
    enabled: list[str] = Field(default_factory=list)

    @classmethod
    def load(cls) -> MimiCatalog:
        return ConfigLoader("FOUNDATION_MIMI").load("configs/deployments/speech-mimi.yaml", cls)


class MimiRuntime:
    """Own native codec and LM state for one session per checkpoint."""

    def __init__(self, config: MimiModel) -> None:
        import torch
        from moshi.models import LMGen
        from moshi.models.loaders import CheckpointInfo

        self.config = config
        checkpoint = CheckpointInfo.from_hf_repo(config.source, revision=config.revision)
        self.mimi: Any = checkpoint.get_mimi(device=config.device)
        self.model: Any = checkpoint.get_moshi(device=config.device, dtype=torch.bfloat16)
        self.generator: Any = LMGen(self.model, **checkpoint.lm_gen_config)
        self.mimi.streaming_forever(1)
        self.generator.streaming_forever(1)
        self.codec_rate = self.mimi.sample_rate
        self.codec_frame = round(self.codec_rate / self.mimi.frame_rate)
        self.lock = asyncio.Lock()
        if config.capability == Capability.TURN_PROJECTION and len(self.model.extra_heads) <= 2:
            raise ValueError("Checkpoint does not contain the semantic pause-prediction head.")
        self.check_audio()

    def prepare_session(self) -> None:
        """Reset streaming state before accepting a new user or interruption."""
        self.mimi.reset_streaming()
        self.generator.reset_streaming()

    def check_audio(self) -> None:
        """Require a real native output before the runtime advertises readiness."""
        warmup = MimiSession(self)
        warmup_frames = PCM_RATE * (2 if self.config.capability == Capability.FULL_DUPLEX_SPEECH else 1)
        if not warmup.push(bytes(warmup_frames * 2)):
            raise ValueError("Mimi startup check produced no output.")


class MimiSession:
    """Resample the shared audio clock and keep the native frame state in order."""

    def __init__(self, runtime: MimiRuntime) -> None:
        import av
        import torch

        self.runtime = runtime
        with torch.inference_mode():
            runtime.prepare_session()
        self.encode = av.AudioResampler(format="flt", layout="mono", rate=runtime.codec_rate)
        self.decode = av.AudioResampler(format="s16", layout="mono", rate=PCM_RATE)
        self.pending = bytearray()
        self.smooth: float | None = None

    def push(self, pcm: bytes, *, final: bool = False) -> list[AudioChunk | TurnEvent]:
        import av
        import numpy as np
        import torch

        runtime = self.runtime
        native_size = runtime.codec_frame * 4  # Float32 input to Mimi.
        if pcm:
            source = np.frombuffer(pcm, dtype="<i2").reshape(1, -1)
            frame = av.AudioFrame.from_ndarray(source, format="s16", layout="mono")
            frame.sample_rate = PCM_RATE
            for block in self.encode.resample(frame):
                self.pending.extend(block.to_ndarray().tobytes())
        if final:
            for block in self.encode.resample(None):
                self.pending.extend(block.to_ndarray().tobytes())
            if len(self.pending) % native_size:
                self.pending.extend(bytes(native_size - len(self.pending) % native_size))
        events: list[AudioChunk | TurnEvent] = []
        with torch.inference_mode():
            while len(self.pending) >= native_size:
                samples = np.frombuffer(bytes(self.pending[:native_size]), dtype=np.float32).copy()
                del self.pending[:native_size]
                tokens = runtime.mimi.encode(torch.from_numpy(samples).to(runtime.config.device)[None, None])
                if runtime.config.capability == Capability.TURN_PROJECTION:
                    scored = runtime.generator.step_with_extra_heads(tokens)
                    if scored is not None:
                        # Kyutai's reference Unmute client uses head 2, class 0.
                        score = float(scored[1][2].float().reshape(-1)[0])
                        self.smooth = score if self.smooth is None else 0.6 * self.smooth + 0.4 * score
                        pause = self.smooth >= runtime.config.pause_threshold
                        events.append(TurnEvent(type="turn", state="yield" if pause else "hold",
                                                confidence=self.smooth if pause else 1 - self.smooth))
                    continue
                predicted = runtime.generator.step(tokens)
                if predicted is None:
                    continue
                output = runtime.mimi.decode(predicted[:, 1:]).cpu().float().numpy().reshape(1, -1)
                frame = av.AudioFrame.from_ndarray(output, format="flt", layout="mono")
                frame.sample_rate = runtime.codec_rate
                for block in self.decode.resample(frame):
                    events.append(self._audio_event(block))
        if final and runtime.config.capability == Capability.FULL_DUPLEX_SPEECH:
            events.extend(self._audio_event(block) for block in self.decode.resample(None))
        return events

    @staticmethod
    def _audio_event(block) -> AudioChunk:
        pcm = block.to_ndarray().astype("<i2", copy=False).tobytes()
        return AudioChunk(type="audio_output", data=base64.b64encode(pcm).decode())


def create_app(load: Callable[[], dict[str, MimiRuntime]] | None = None) -> FastAPI:
    """Expose the configured Kyutai models through the private PCM contract."""
    runtimes: dict[str, MimiRuntime] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if load is not None:
            runtimes.update(load())
        else:
            catalog = MimiCatalog.load()
            known = {entry.name: entry for entry in catalog.models}
            runtimes.update({name: MimiRuntime(known[name]) for name in catalog.enabled})
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    def health() -> SpeechWorkerHealth:
        return SpeechWorkerHealth(status="ready", realtime_protocol="foundation.speech.v1",
                                  models={name: [runtime.config.capability] for name, runtime in runtimes.items()})

    @app.websocket("/internal/speech/realtime")
    async def realtime(socket: WebSocket) -> None:
        if SPEECH_PROTOCOL not in socket.scope.get("subprotocols", []):
            await socket.close(code=1008)
            return
        await socket.accept(subprotocol=SPEECH_PROTOCOL)
        try:
            start = WorkerStart.model_validate_json(await asyncio.wait_for(socket.receive_text(), 5))
            runtime = runtimes.get(start.model)
            if not runtime or start.capability != runtime.config.capability:
                await socket.close(code=1008)
                return
            if runtime.lock.locked():
                await socket.close(code=1013)
                return
            async with runtime.lock:
                session = await run_in_threadpool(MimiSession, runtime)
                await socket.send_json({"type": "ready"})
                while True:
                    event = INPUT_EVENTS.validate_json(await socket.receive_text())
                    if event.type == "interrupt":
                        session = await run_in_threadpool(MimiSession, runtime)
                    elif event.type in {"audio", "end_input"}:
                        if event.type == "audio" and event.track == "assistant":
                            continue
                        pcm = base64.b64decode(event.data) if event.type == "audio" else b""
                        final = event.type == "end_input"
                        for output in await run_in_threadpool(session.push, pcm, final=final):
                            await socket.send_text(output.model_dump_json(exclude_none=True))
                        if final:
                            await socket.send_json({"type": "done"})
                            break
            await socket.close()
        except WebSocketDisconnect:
            return
        except (TimeoutError, ValueError):
            await socket.close(code=1008)
    return app
