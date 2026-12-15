"""Transport-neutral realtime speech contracts and event validation."""

from __future__ import annotations

import base64
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, TypeAdapter, field_validator

from llm_platform.schemas.enums import Capability

# One platform transport format; worker adapters resample native model audio.
PCM_RATE = 16_000
MAX_AUDIO_CHUNK = 16_000  # 500 ms at PCM16 mono
MAX_EVENT_BYTES = 24_000
REALTIME_PROFILES = {
    Capability.STREAMING_VAD: ({"audio"}, "speech_intervals"),
    Capability.STREAMING_ASR: ({"audio"}, "text"),
    Capability.TURN_COMPLETION: ({"audio", "text"}, "turn_signal"),
    Capability.TURN_PROJECTION: ({"audio"}, "turn_signal"),
    Capability.STREAMING_TTS: ({"text"}, "audio"),
    Capability.LOW_LATENCY_TTS: ({"text"}, "audio"),
    Capability.FULL_DUPLEX_SPEECH: ({"audio"}, "audio"),
    Capability.SPEECH_SYNTHESIS: ({"text"}, "audio"),
    Capability.SPOKEN_REPLY: ({"audio"}, "audio"),
}
SPEECH_PROTOCOL: Literal["foundation.speech.v1"] = "foundation.speech.v1"


class SpeechCandidateGroup(BaseModel):
    """Research candidates for a platform component, not deployment claims."""

    name: str
    capabilities: list[Capability] = Field(min_length=1)
    primary: str
    alternative: str | None = None
    primary_source: HttpUrl | None = None
    alternative_source: HttpUrl | None = None
    primary_note: str = ""
    alternative_note: str = ""


class SpeechCatalog(BaseModel):
    """Read-only operator catalog separate from actual registry inventory."""

    groups: list[SpeechCandidateGroup] = Field(default_factory=list)


class Event(BaseModel):
    """Reject fields outside the versioned protocol."""

    model_config = ConfigDict(extra="forbid")


class SessionStart(Event):
    """Authenticate and choose a task before sending audio or text."""

    type: Literal["start"]
    api_key: str = Field(default="", max_length=1024)
    capability: Capability
    system_prompt: str | None = Field(default=None, min_length=1, max_length=2048, pattern=r"\S")
    deployment_id: str | None = Field(default=None, min_length=1, max_length=128)


class WorkerStart(Event):
    """Select the worker model; gateway credentials stay at the gateway."""

    type: Literal["start"]
    model: str = Field(min_length=1, max_length=256)
    capability: Capability
    system_prompt: str | None = Field(default=None, min_length=1, max_length=2048, pattern=r"\S")


class AudioChunk(Event):
    """An ordered PCM16LE mono frame, with optional two-speaker alignment.

    Attributes:
        data: Base64 audio bytes without container headers.
        track: Speaker channel. Omitted frames belong to the user.
        offset_samples: Absolute position on the session's 16 kHz audio
            timeline. Required for a separate assistant reference track.
    """

    type: Literal["audio", "audio_output"]
    data: str = Field(min_length=4, max_length=4 * ((MAX_AUDIO_CHUNK + 2) // 3))
    track: Literal["user", "assistant"] | None = None
    offset_samples: int | None = Field(default=None, ge=0, le=PCM_RATE * 3600)

    @field_validator("data")
    @classmethod
    def valid_pcm(cls, value: str) -> str:
        data = base64.b64decode(value, validate=True)
        if not data or len(data) % 2 or len(data) > MAX_AUDIO_CHUNK:
            raise ValueError("Expected a bounded PCM16 audio chunk.")
        return value


class TextInput(Event):
    """Text to synthesize or transcript context for turn completion."""

    type: Literal["text"]
    text: str = Field(min_length=1, max_length=2048)


class Control(Event):
    """End input without disconnecting, or request interruption."""

    type: Literal["end_input", "interrupt"]


class TranscriptEvent(Event):
    """A partial hypothesis or a finalized transcription segment."""

    type: Literal["transcript"]
    text: str = Field(max_length=4096)
    final: bool


class SpeechEvent(Event):
    """A streaming VAD boundary on the input audio timeline."""

    type: Literal["speech"]
    state: Literal["started", "ended"]
    offset_seconds: float = Field(ge=0, allow_inf_nan=False)


class TurnEvent(Event):
    """A model-produced conversational signal, not an automatic action."""

    type: Literal["turn"]
    state: Literal["continue", "complete", "hold", "yield", "interruption", "backchannel", "wait"]
    confidence: float | None = Field(default=None, ge=0, le=1)


class Done(Event):
    """Worker has flushed all final results for this session."""

    type: Literal["done"]


class WorkerReady(Event):
    """Acknowledge that the private worker accepted the selected model."""

    type: Literal["ready"]


INPUT_EVENTS: TypeAdapter[AudioChunk | TextInput | Control] = TypeAdapter(
    Annotated[AudioChunk | TextInput | Control, Field(discriminator="type")]
)
OUTPUT_EVENTS: TypeAdapter[AudioChunk | TranscriptEvent | SpeechEvent | TurnEvent | Done] = TypeAdapter(Annotated[
    AudioChunk | TranscriptEvent | SpeechEvent | TurnEvent | Done, Field(discriminator="type")
])
OUTPUT_TYPES = {
    "audio": {"audio_output"},
    "text": {"transcript"},
    "speech_intervals": {"speech"},
    "turn_signal": {"turn"},
}
