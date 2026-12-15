"""Private stateful worker for the pinned single-speaker MaAI VAP checkpoint."""

from __future__ import annotations

import asyncio
import base64
import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from queue import Empty
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from llm_platform.schemas.enums import Capability
from llm_platform.schemas.realtime_speech import (
    INPUT_EVENTS,
    SPEECH_PROTOCOL,
    TurnEvent,
    WorkerStart,
)
from llm_platform.schemas.speech import SpeechWorkerHealth
from llm_platform.utils.config_loader import ConfigLoader


class VAPConfig(BaseModel):
    """Pinned encoder and checkpoint settings for microphone-only projection."""

    name: str
    source: str
    revision: str
    file: str
    codec_source: str
    codec_revision: str
    hold_threshold: float = Field(gt=0, lt=1)

    @classmethod
    def load(cls) -> VAPConfig:
        return ConfigLoader("FOUNDATION_VAP").load("configs/deployments/speech-vap.yaml", cls)


class VAPRuntime:
    """Run the native streaming model without using a local audio device."""

    def __init__(self, config: VAPConfig) -> None:
        import torch
        from huggingface_hub import hf_hub_download
        from maai import Maai, MaaiInput

        self.config = config
        torch.set_num_threads(2)
        weights = hf_hub_download(config.source, config.file, revision=config.revision)
        encoder = hf_hub_download(config.codec_source, "continuous_mimi_int8.onnx", revision=config.codec_revision)
        metadata = hf_hub_download(config.codec_source, "continuous_mimi_int8.json", revision=config.codec_revision)
        self.model: Any = Maai(
            mode="vap", lang="en", audio_ch1=MaaiInput.Chunk(), frame_rate=12.5, model_type="normal-ver2",
            device="cpu", local_model=weights, mimi_onnx_precision="int8",
            mimi_local_onnx_int8_path=encoder, mimi_local_onnx_int8_meta_path=metadata, mimi_onnx_cpu_intra_threads=2,
        )
        self.pending = bytearray()
        self.reset()
        if not self.step(bytes(self.model.audio_samples_per_frame * 8)):
            raise RuntimeError("VAP warm-up did not produce a turn score.")
        self.reset()

    def reset(self) -> None:
        """Reset cross-frame encoder state at the session boundary."""
        self.pending.clear()
        self.model.reset_runtime_state()
        while not self.model.result_dict_queue.empty():
            self.model.result_dict_queue.get_nowait()

    def step(self, pcm: bytes) -> list[TurnEvent]:
        """Convert the native single-speaker future activity score to hold/yield."""
        import numpy as np
        import torch

        self.pending.extend(pcm)
        # MaAI reuses the preceding context internally; don't resend it.
        size = self.model.audio_samples_per_frame * 2
        result = []
        with torch.inference_mode():
            while len(self.pending) >= size:
                chunk = bytes(self.pending[:size])
                del self.pending[:size]
                samples = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768
                self.model.process(samples, np.zeros_like(samples))
                try:
                    score = float(self.model.result_dict_queue.get_nowait()["p_future"])
                except Empty:
                    continue
                if math.isfinite(score):
                    score = min(1.0, max(0.0, score))
                    hold = score >= self.config.hold_threshold
                    result.append(TurnEvent(type="turn", state="hold" if hold else "yield",
                                            confidence=score if hold else 1 - score))
        return result


def create_app() -> FastAPI:
    """Expose the local VAP runtime through the platform worker protocol."""
    runtime: VAPRuntime
    session_lock = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        nonlocal runtime
        runtime = VAPRuntime(VAPConfig.load())
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    def health() -> SpeechWorkerHealth:
        return SpeechWorkerHealth(status="ready", realtime_protocol="foundation.speech.v1",
                                  models={runtime.config.name: Capability.TURN_PROJECTION})

    @app.websocket("/internal/speech/realtime")
    async def realtime(socket: WebSocket) -> None:
        if SPEECH_PROTOCOL not in socket.scope.get("subprotocols", []):
            await socket.close(code=1008)
            return
        await socket.accept(subprotocol=SPEECH_PROTOCOL)
        try:
            start = WorkerStart.model_validate_json(await asyncio.wait_for(socket.receive_text(), 5))
            if start.model != runtime.config.name or start.capability != Capability.TURN_PROJECTION:
                await socket.close(code=1008)
                return
            if session_lock.locked():
                await socket.close(code=1013)
                return
            async with session_lock:
                await run_in_threadpool(runtime.reset)
                await socket.send_json({"type": "ready"})
                while True:
                    event = INPUT_EVENTS.validate_json(await socket.receive_text())
                    if event.type == "end_input":
                        await socket.send_json({"type": "done"})
                        break
                    if event.type == "interrupt":
                        await run_in_threadpool(runtime.reset)
                    if event.type == "audio" and event.track != "assistant":
                        for signal in await run_in_threadpool(runtime.step, base64.b64decode(event.data)):
                            await socket.send_text(signal.model_dump_json())
            await socket.close()
        except WebSocketDisconnect:
            return
        except (ValueError, TimeoutError):
            await socket.close(code=1008)
    return app
