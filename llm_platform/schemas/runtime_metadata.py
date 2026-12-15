"""Allowlisted runtime diagnostics, never a config or request dump."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from llm_platform.schemas.enums import Capability

LFM_PUBLIC_PROMPTS = {
    Capability.TRANSCRIPTION: "Perform ASR.",
    Capability.SPEECH_SYNTHESIS: "Perform TTS. Use the US female voice.",
    Capability.SPOKEN_REPLY: "Respond with interleaved text and audio.",
}
LFM_AUDIO_TEMPERATURE = 0.8
LFM_AUDIO_TOP_K = {Capability.SPOKEN_REPLY: 4, Capability.SPEECH_SYNTHESIS: 64}


class LFMDefaults(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    max_new_tokens: int = Field(ge=32, le=512)
    max_audio_seconds: int | None = Field(default=None, ge=1, le=30)
    audio_temperature: float | None = Field(default=None, ge=0, le=2)
    audio_top_k: int | None = Field(default=None, ge=1, le=2048)


class LFMDeclaration(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protocol: Literal["lfm-runtime-metadata-v1"] = "lfm-runtime-metadata-v1"
    model: str
    operations: dict[Capability, LFMDefaults]
    # Identifiers only: the worker never sends arbitrary configured instructions.
    public_presets: list[Capability]
    spoken_reply_controls: bool = False


def describe_operations(capabilities: list[Capability], declaration: LFMDeclaration | None) -> dict:
    result = {}
    for capability in capabilities:
        defaults = declaration.operations.get(capability) if declaration and capability in LFM_PUBLIC_PROMPTS else None
        prompt = (LFM_PUBLIC_PROMPTS.get(capability)
                  if declaration and defaults and capability in declaration.public_presets else None)
        result[str(capability)] = {
            "status": "verified" if prompt is not None else "unverified",
            "system_prompt": prompt,
            "defaults": defaults.model_dump(exclude_none=True) if defaults else {},
            **({
                "supports_custom_system_prompt": bool(declaration and declaration.spoken_reply_controls and defaults),
                "supports_text_input": bool(declaration and declaration.spoken_reply_controls and defaults),
            } if capability == Capability.SPOKEN_REPLY else {}),
        }
    return result
