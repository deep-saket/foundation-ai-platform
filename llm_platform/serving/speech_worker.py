"""Optional CPU worker with independent VAD and transcription runtimes."""

from __future__ import annotations

import io
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from threading import Lock
from typing import TYPE_CHECKING

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from llm_platform.schemas.enums import Capability
from llm_platform.schemas.modalities import InlineAudio, decode_media
from llm_platform.schemas.speech import (
    SpeechInterval,
    SpeechWorkerHealth,
    SpeechWorkerRequest,
    Transcription,
    VoiceActivity,
)
from llm_platform.utils.config_loader import ConfigLoader

if TYPE_CHECKING:
    from numpy.typing import NDArray

SAMPLE_RATE = 16_000


class SpeechWorkerConfig(BaseModel):
    """Model identities and runtime settings for the reference CPU placement."""

    vad_name: str
    vad_version: str
    vad_threshold: float = Field(gt=0, lt=1)
    asr_name: str
    asr_revision: str
    asr_language: str | None = None
    cpu_threads: int = Field(default=4, ge=1)

    @classmethod
    def load(cls) -> SpeechWorkerConfig:
        """Load the same catalog for worker startup and registry enrollment."""
        return ConfigLoader("FOUNDATION_SPEECH").load("configs/deployments/speech.yaml", cls)


class CPUSpeechWorker:
    """Keep the configured models resident and bound ASR concurrency."""

    def __init__(self, config: SpeechWorkerConfig) -> None:
        from faster_whisper import WhisperModel
        from faster_whisper.utils import download_model
        from faster_whisper.vad import get_vad_model

        self.config = config
        get_vad_model()
        weights = download_model(config.asr_name, revision=config.asr_revision)
        self._asr = WhisperModel(weights, device="cpu", compute_type="int8", cpu_threads=config.cpu_threads)
        self._asr_lock = Lock()

    @staticmethod
    def _samples(audio: InlineAudio) -> NDArray:
        """Decode and resample validated WAV input to mono 16 kHz."""
        from av.error import FFmpegError
        from faster_whisper.audio import decode_audio

        _, data = decode_media(audio.url, {"audio/wav", "audio/x-wav", "audio/wave"})
        try:
            samples = decode_audio(io.BytesIO(data), sampling_rate=SAMPLE_RATE)
        except (ValueError, FFmpegError) as error:
            raise HTTPException(status_code=400, detail="The audio could not be decoded.") from error
        if not samples.size:
            raise HTTPException(status_code=400, detail="The audio has no samples.")
        return samples

    def detect(self, request: SpeechWorkerRequest) -> VoiceActivity:
        """Return voiced intervals in seconds on the original clip timeline."""
        from faster_whisper.vad import get_speech_timestamps

        if request.model != self.config.vad_name:
            raise HTTPException(status_code=404, detail="VAD model unavailable.")
        intervals = get_speech_timestamps(
            self._samples(request.audio), sampling_rate=SAMPLE_RATE,
            threshold=self.config.vad_threshold, min_speech_duration_ms=100,
            min_silence_duration_ms=300, speech_pad_ms=80,
        )
        return VoiceActivity(segments=[
            SpeechInterval(start=part["start"] / SAMPLE_RATE, end=part["end"] / SAMPLE_RATE)
            for part in intervals
        ])

    def transcribe(self, request: SpeechWorkerRequest) -> Transcription:
        """Return the recognized text without fabricating text for silence."""
        if request.model != self.config.asr_name:
            raise HTTPException(status_code=404, detail="ASR model unavailable.")
        language = request.language or self.config.asr_language
        if self.config.asr_language and language != self.config.asr_language:
            raise HTTPException(status_code=400, detail="The language is unavailable for this model.")
        samples = self._samples(request.audio)
        if not self._asr_lock.acquire(blocking=False):
            raise HTTPException(status_code=503, detail="The transcription model is busy.")
        try:
            try:
                segments, info = self._asr.transcribe(samples, language=language, vad_filter=True, beam_size=1)
                text = "".join(segment.text for segment in segments).strip()
            except ValueError as error:
                raise HTTPException(status_code=400, detail="The transcription language is unsupported.") from error
        finally:
            self._asr_lock.release()
        return Transcription(text=text, language=info.language)


def create_app() -> FastAPI:
    """Build the private worker. Startup succeeds only when weights are loaded."""
    worker: CPUSpeechWorker

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        nonlocal worker
        worker = CPUSpeechWorker(SpeechWorkerConfig.load())
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    def health() -> SpeechWorkerHealth:
        return SpeechWorkerHealth(status="ready", models={
            worker.config.vad_name: Capability.VOICE_ACTIVITY_DETECTION,
            worker.config.asr_name: Capability.TRANSCRIPTION,
        })

    @app.post("/internal/speech/voice_activity_detection")
    def detect(payload: SpeechWorkerRequest) -> VoiceActivity:
        return worker.detect(payload)

    @app.post("/internal/speech/transcription")
    def transcribe(payload: SpeechWorkerRequest) -> Transcription:
        return worker.transcribe(payload)

    return app
