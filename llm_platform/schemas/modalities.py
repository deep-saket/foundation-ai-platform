"""Validated chat media parts and deployment input/output declarations."""

from __future__ import annotations

import base64
import binascii
import io
import wave
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_MEDIA_BYTES = 4 * 1024 * 1024
MAX_MEDIA_URL_LENGTH = ((MAX_MEDIA_BYTES + 2) // 3) * 4 + 64
MAX_AUDIO_SECONDS = 30


def decode_media(url: str, allowed_types: set[str]) -> tuple[str, bytes]:
    """Decode an inline attachment after checking its type and size."""
    header, separator, encoded = url.partition(",")
    mime = header.removeprefix("data:").removesuffix(";base64")
    if not separator or mime not in allowed_types or header != f"data:{mime};base64":
        raise ValueError("Use a base64 data URL with a supported media type.")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as error:
        raise ValueError("Attachment has invalid base64 content.") from error
    if not data or len(data) > MAX_MEDIA_BYTES:
        raise ValueError("Attachment must be between 1 byte and 4 MiB.")
    return mime, data


class TextPart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["text"]
    text: str


class InlineImage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: str = Field(max_length=MAX_MEDIA_URL_LENGTH)

    @field_validator("url")
    @classmethod
    def validate_image(cls, url: str) -> str:
        mime, data = decode_media(url, {"image/png", "image/jpeg"})
        signature = b"\x89PNG\r\n\x1a\n" if mime == "image/png" else b"\xff\xd8\xff"
        if not data.startswith(signature):
            raise ValueError("Attachment does not match the declared image format.")
        return url


class InlineAudio(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: str = Field(max_length=MAX_MEDIA_URL_LENGTH)

    @field_validator("url")
    @classmethod
    def validate_audio(cls, url: str) -> str:
        _, data = decode_media(url, {"audio/wav", "audio/x-wav", "audio/wave"})
        try:
            with wave.open(io.BytesIO(data), "rb") as audio:
                frames, rate = audio.getnframes(), audio.getframerate()
                if not 0 < frames <= rate * MAX_AUDIO_SECONDS:
                    raise ValueError("WAV audio must be between 0 and 30 seconds.")
                expected = frames * audio.getnchannels() * audio.getsampwidth()
                if expected > len(data) or len(audio.readframes(frames)) != expected:
                    raise ValueError("WAV audio is incomplete.")
        except (wave.Error, EOFError) as error:
            raise ValueError("Attachment must be a valid PCM WAV file.") from error
        return url


class ImagePart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["image_url"]
    image_url: InlineImage


class AudioPart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["audio_url"]
    audio_url: InlineAudio


ChatContentPart = Annotated[TextPart | ImagePart | AudioPart, Field(discriminator="type")]
PART_MODALITIES = {"text": "text", "image_url": "image", "audio_url": "audio"}


class ModalityProfile(BaseModel):
    """Describe enabled input combinations and outputs for one deployment."""

    inputs: list[frozenset[str]] = Field(default_factory=lambda: [frozenset({"text"})])
    outputs: frozenset[str] = frozenset({"text"})

    def supports(self, inputs: frozenset[str], output: str) -> bool:
        return output in self.outputs and any(inputs <= combination for combination in self.inputs)


def deployment_modalities(metadata: dict) -> ModalityProfile:
    """Read the profile from existing deployment metadata, with a text default."""
    return ModalityProfile.model_validate(metadata.get("modalities", {}))
