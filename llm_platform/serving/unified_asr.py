"""NeMo unified checkpoints with offline and buffered streaming inference."""

from __future__ import annotations

import asyncio
import base64
import io
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from threading import Lock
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
    TranscriptEvent,
    WorkerStart,
)
from llm_platform.schemas.speech import (
    SpeechWorkerHealth,
    SpeechWorkerRequest,
    Transcription,
)
from llm_platform.utils.config_loader import ConfigLoader

CATALOG = "configs/deployments/speech-unified-asr.yaml"
CAPABILITIES = [Capability.TRANSCRIPTION.value, Capability.STREAMING_ASR.value]


class UnifiedModel(BaseModel):
    """A native NeMo archive and its language-conditioning configuration."""

    name: str
    family: str
    source: str
    file: str
    revision: str
    language: str | None = None
    language_prompt: bool = False


class UnifiedCatalog(BaseModel):
    """Pinned models and CPU inference thread count."""

    models: list[UnifiedModel]
    threads: int = Field(default=6, ge=1, le=32)

    @classmethod
    def load(cls) -> UnifiedCatalog:
        return ConfigLoader("FOUNDATION_UNIFIED_ASR").load(CATALOG, cls)


class UnifiedRuntime:
    """Own one checkpoint and serialize mutable native attention settings."""

    def __init__(self, config: UnifiedModel) -> None:
        from huggingface_hub import hf_hub_download
        from nemo.collections.asr.models import ASRModel
        from nemo.collections.asr.parts.submodules.rnnt_decoding import (
            RNNTDecodingConfig,
        )

        self.config = config
        path = hf_hub_download(config.source, config.file, revision=config.revision)
        self.model: Any = ASRModel.restore_from(path, map_location="cpu")
        self.model.freeze()
        self.model.preprocessor.featurizer.dither = 0.0
        self.model.preprocessor.featurizer.pad_to = 0
        decoding = RNNTDecodingConfig(strategy="greedy_batch")
        decoding.greedy.loop_labels = True
        decoding.greedy.use_cuda_graph_decoder = False
        decoding.fused_batch_size = -1
        self.model.change_decoding_strategy(decoding)
        self.lock = Lock()
        self.offline_context = list(self.model.encoder.att_context_size)

    def prompt_options(self, language: str | None = None) -> dict[str, Any]:
        """Resolve a configured language using the checkpoint's native prompt IDs.

        Args:
            language: Optional target language. Defaults to the configured language
                or the checkpoint's automatic language prompt.

        Returns:
            Native forward keyword arguments, or an empty mapping for plain RNNT.

        Raises:
            ValueError: The requested language is not supported by this checkpoint.
        """
        if not self.config.language_prompt:
            return {}
        import torch

        target = language or self.config.language or "auto"
        prompts = self.model.cfg.model_defaults.get("prompt_dictionary", {})
        if target not in prompts:
            raise ValueError(f"Checkpoint does not support language prompt {target!r}.")
        return {"prompt_indices": torch.tensor([prompts[target]], dtype=torch.long)}

    def clip(self, data: bytes, language: str | None) -> Transcription:
        """Decode a full-context clip without the model training dataloader."""
        import librosa
        import soundfile as sf
        import torch

        self.model.encoder.set_default_att_context_size(self.offline_context)
        samples, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        mono = samples.mean(axis=1)
        if rate != PCM_RATE:
            mono = librosa.resample(mono, orig_sr=rate, target_sr=PCM_RATE)
        audio = torch.from_numpy(mono).unsqueeze(0)
        options = self.prompt_options(language)
        with torch.inference_mode():
            encoded, length = self.model(input_signal=audio, input_signal_length=torch.tensor([audio.shape[1]]),
                                         **options)
            decoder = self.model.decoding.decoding.decoding_computer
            hyps, _ = decoder(x=encoded.transpose(1, 2), out_len=length, prev_batched_state=None)
            text = self.model.tokenizer.ids_to_text(hyps.transcript[0, :int(hyps.current_lengths[0])].tolist())
        return Transcription(text=text, language=language or self.config.language)


class UnifiedSession:
    """Carry the RNNT decoder state across causal chunks plus right context."""

    def __init__(self, runtime: UnifiedRuntime) -> None:
        import torch
        from nemo.collections.asr.parts.utils.streaming_utils import (
            ContextSize,
            StreamingBatchedAudioBuffer,
        )

        self.model = runtime.model
        self.pending = bytearray()
        self.first = True
        self.state = None
        self.tokens: list[int] = []
        self.stride = int(PCM_RATE * self.model.cfg.preprocessor.window_stride) * self.model.encoder.subsampling_factor
        context = (70, 7, 7)  # 5.60 / 0.56 / 0.56 seconds for the official 80 ms encoder frame.
        self.model.encoder.set_default_att_context_size(list(context))
        self.context = ContextSize(*(size * self.stride for size in context))
        self.buffer = StreamingBatchedAudioBuffer(
            batch_size=1, context_samples=self.context, dtype=torch.float32, device="cpu",
        )
        self.decoder = self.model.decoding.decoding.decoding_computer
        self.prompt_options = runtime.prompt_options()

    def push(self, pcm: bytes = b"", *, final: bool = False) -> str:
        """Advance complete windows, reserving the last window for the flush."""
        self.pending.extend(pcm)
        while self.pending:
            required = 2 * (self.context.chunk + (self.context.right if self.first else 0))
            if not final and len(self.pending) <= required:
                break
            size = min(required, len(self.pending))
            last = final and size == len(self.pending)
            packet = bytes(self.pending[:size])
            del self.pending[:size]
            self._decode(packet, last=last)
            self.first = False
        return self.model.tokenizer.ids_to_text(self.tokens) if self.tokens else ""

    def _decode(self, pcm: bytes, *, last: bool) -> None:
        import numpy as np
        import torch

        audio = torch.from_numpy(np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768).unsqueeze(0)
        length = torch.tensor([audio.shape[1]])
        with torch.inference_mode():
            self.buffer.add_audio_batch_(audio, length, last, torch.tensor([last]))
            encoded, encoded_length = self.model(
                input_signal=self.buffer.samples, input_signal_length=self.buffer.context_size_batch.total(),
                **self.prompt_options,
            )
            context = self.buffer.context_size_batch.subsample(factor=self.stride)
            left = int(context.left[0])
            decode_length = (encoded_length - left) if last else context.chunk
            if int(decode_length[0]) <= 0:
                return
            hyps, self.state = self.decoder(x=encoded.transpose(1, 2)[:, left:],
                                            out_len=decode_length, prev_batched_state=self.state)
            self.tokens.extend(hyps.transcript[0, :int(hyps.current_lengths[0])].tolist())


def create_app() -> FastAPI:
    """Provide private transcriptions for the configured NeMo checkpoints."""
    runtimes: dict[str, UnifiedRuntime] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        import torch

        catalog = UnifiedCatalog.load()
        torch.set_num_threads(catalog.threads)
        runtimes.update({entry.name: UnifiedRuntime(entry) for entry in catalog.models})
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    def health() -> SpeechWorkerHealth:
        return SpeechWorkerHealth(status="ready", realtime_protocol="foundation.speech.v1",
                                  models={name: CAPABILITIES for name in runtimes})

    @app.post("/internal/speech/transcription")
    def transcribe(request: SpeechWorkerRequest) -> Transcription:
        runtime = runtimes.get(request.model)
        if not runtime:
            raise HTTPException(404, "Unified ASR model is not loaded.")
        if runtime.config.language and request.language and request.language != runtime.config.language:
            raise HTTPException(400, "This deployment does not support the requested language.")
        _, wav = decode_media(request.audio.url, {"audio/wav", "audio/x-wav", "audio/wave"})
        if not runtime.lock.acquire(blocking=False):
            raise HTTPException(503, "Unified ASR model already has an active request.")
        try:
            return runtime.clip(wav, request.language)
        except ValueError as error:
            raise HTTPException(400, "The audio or language was not accepted.") from error
        finally:
            runtime.lock.release()

    @app.websocket("/internal/speech/realtime")
    async def realtime(socket: WebSocket) -> None:
        if SPEECH_PROTOCOL not in socket.scope.get("subprotocols", []):
            await socket.close(code=1008)
            return
        await socket.accept(subprotocol=SPEECH_PROTOCOL)
        held = None
        try:
            start = WorkerStart.model_validate_json(await asyncio.wait_for(socket.receive_text(), 5))
            runtime = runtimes.get(start.model)
            if not runtime or start.capability != Capability.STREAMING_ASR:
                await socket.close(code=1008)
                return
            if not runtime.lock.acquire(blocking=False):
                await socket.close(code=1013)
                return
            held = runtime.lock
            stream = await run_in_threadpool(UnifiedSession, runtime)
            await socket.send_json({"type": "ready"})
            previous = ""
            while True:
                event = INPUT_EVENTS.validate_json(await socket.receive_text())
                if event.type == "interrupt":
                    stream = await run_in_threadpool(UnifiedSession, runtime)
                    previous = ""
                elif event.type in {"audio", "end_input"}:
                    final = event.type == "end_input"
                    pcm = base64.b64decode(event.data) if event.type == "audio" else b""
                    result = await run_in_threadpool(stream.push, pcm, final=final)
                    if final or result != previous:
                        await socket.send_text(TranscriptEvent(type="transcript", text=result[-4096:], final=final).model_dump_json())
                    previous = result
                    if final:
                        await socket.send_json({"type": "done"})
                        break
            await socket.close()
        except WebSocketDisconnect:
            return
        except (TimeoutError, ValueError):
            await socket.close(code=1008)
        finally:
            if held:
                held.release()

    return app
