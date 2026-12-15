"""Contracts for clip-based voice activity detection and transcription."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from llm_platform.schemas.enums import Capability
from llm_platform.schemas.modalities import InlineAudio
from llm_platform.schemas.routing import RouteDecision

SPEECH_OUTPUTS = {
    Capability.VOICE_ACTIVITY_DETECTION: "speech_intervals",
    Capability.TRANSCRIPTION: "text",
}


class SpeechRequest(BaseModel):
    """Select a deployment explicitly or let the router pick one by capability.

    Attributes:
        audio: Inline PCM WAV data URL (up to 4 MiB and 30 seconds).
        deployment_id: Exact Ready deployment, or null for automatic routing.
    """

    model_config = ConfigDict(extra="forbid")
    audio: InlineAudio
    deployment_id: str | None = Field(default=None, min_length=1, max_length=128)


class TranscriptionRequest(SpeechRequest):
    """Request a transcript, optionally guiding language detection."""

    language: str | None = Field(default=None, pattern=r"^[a-z]{2,3}$")


class SpeechInterval(BaseModel):
    """Half-open range of speech in seconds from the start of the clip."""

    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_range(self) -> SpeechInterval:
        if self.end <= self.start:
            raise ValueError("Speech interval end must follow its start.")
        return self


class VoiceActivity(BaseModel):
    """Detected speech intervals; an empty list indicates no speech."""

    segments: list[SpeechInterval]


class Transcription(BaseModel):
    """Recognized text and detected or specified language."""

    text: str
    language: str | None = None


class SpeechWorkerRequest(BaseModel):
    """Private worker request. The selected model comes from registry metadata."""

    model_config = ConfigDict(extra="forbid")
    model: str = Field(min_length=1, max_length=256)
    audio: InlineAudio
    language: str | None = Field(default=None, pattern=r"^[a-z]{2,3}$")


class SpeechWorkerHealth(BaseModel):
    """Advertise the models the worker is currently ready to serve."""

    status: Literal["ready"]
    models: dict[str, str | list[str]]
    realtime_protocol: Literal["foundation.speech.v1"] | None = None


class SpeechResponse[T: (VoiceActivity, Transcription)](BaseModel):
    """Return a typed clip result and the deployment that produced it."""

    request_id: str
    route: RouteDecision
    result: T
