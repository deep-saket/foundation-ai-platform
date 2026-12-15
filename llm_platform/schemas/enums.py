"""Shared enumerations used across the platform."""

from __future__ import annotations

from enum import StrEnum


class Capability(StrEnum):
    CHAT = "chat"
    REASONING = "reasoning"
    TOOL_CALLING = "tool_calling"
    SUMMARIZATION = "summarization"
    CODE_GENERATION = "code_generation"
    EMBEDDING = "embedding"
    EVALUATION = "evaluation"
    CLASSIFICATION = "classification"
    VOICE_ACTIVITY_DETECTION = "voice_activity_detection"
    TRANSCRIPTION = "transcription"
    STREAMING_VAD = "streaming_vad"
    STREAMING_ASR = "streaming_asr"
    TURN_COMPLETION = "turn_completion"
    TURN_PROJECTION = "turn_projection"
    STREAMING_TTS = "streaming_tts"
    LOW_LATENCY_TTS = "low_latency_tts"
    FULL_DUPLEX_SPEECH = "full_duplex_speech"
    SPEECH_SYNTHESIS = "speech_synthesis"
    SPOKEN_REPLY = "spoken_reply"


class ModelStatus(StrEnum):
    REGISTERED = "registered"
    DEPLOYED = "deployed"
    DISABLED = "disabled"
    FAILED = "failed"


class DeploymentStatus(StrEnum):
    PENDING = "pending"
    READY = "ready"
    UNLOADED = "unloaded"
    FAILED = "failed"


class LifecycleState(StrEnum):
    HOT = "HOT"
    WARM = "WARM"
    COLD = "COLD"
    FAILED = "FAILED"


class EngineType(StrEnum):
    VLLM = "vllm"
    HUGGINGFACE_TRANSFORMERS = "huggingface-transformers"
    TENSORRT_LLM = "tensorrt-llm"
    SGLANG = "sglang"
    TGI = "tgi"
    NIM = "nim"
    EXTERNAL_API = "external-api"
    SPEECH_HTTP = "speech-http"
