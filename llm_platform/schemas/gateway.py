"""Gateway API schemas."""

from __future__ import annotations

from typing import Annotated, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from llm_platform.schemas.enums import Capability
from llm_platform.schemas.modalities import PART_MODALITIES, ChatContentPart
from llm_platform.schemas.registry import (
    DeploymentCreateRequest,
    DeploymentRecord,
    ModelRecord,
    ModelRegistrationRequest,
)
from llm_platform.schemas.routing import RouteDecision
from llm_platform.schemas.validation import ValidationReport


class ChatMessage(BaseModel):
    """Single chat message in OpenAI-compatible shape."""

    role: str
    content: str | Annotated[list[ChatContentPart], Field(min_length=1)]


class ChatCompletionRequest(BaseModel):
    """Unified chat completion request used by the gateway and services."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(default_factory=lambda: str(uuid4()))
    capability: Capability | str = Capability.CHAT
    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    stream: Literal[False] = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def input_modalities(self) -> frozenset[str]:
        """Return the modalities used across the whole conversation."""
        return frozenset(
            modality
            for message in self.messages
            for modality in (
                ["text"] if isinstance(message.content, str)
                else [PART_MODALITIES[part.type] for part in message.content]
            )
        )

    @model_validator(mode="after")
    def limit_attachments(self) -> ChatCompletionRequest:
        """Bound media processing across a request, including earlier turns."""
        count = sum(
            part.type != "text"
            for message in self.messages
            if isinstance(message.content, list)
            for part in message.content
        )
        if count > 1:
            raise ValueError("Send at most one image or audio attachment per conversation request.")
        if count and self.metadata.get("backend_payload"):
            raise ValueError("Backend payload overrides are unavailable for media requests.")
        return self


class ChatCompletionResponse(BaseModel):
    """Internal chat completion response with routing metadata."""

    request_id: str
    status: str
    route: RouteDecision
    message: str


class OpenAIChatMessage(BaseModel):
    """OpenAI-compatible assistant message."""

    role: str = "assistant"
    content: str


class OpenAIChatChoice(BaseModel):
    """OpenAI-compatible chat completion choice."""

    index: int
    message: OpenAIChatMessage
    finish_reason: str = "stop"


class OpenAIChatUsage(BaseModel):
    """OpenAI-compatible usage block."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class OpenAIChatCompletionResponse(BaseModel):
    """OpenAI-compatible chat completion response."""

    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[OpenAIChatChoice]
    usage: OpenAIChatUsage = Field(default_factory=OpenAIChatUsage)


class ModelRegisterRequest(ModelRegistrationRequest):
    pass


class ModelDeployRequest(DeploymentCreateRequest):
    pass


class ModelUnloadRequest(BaseModel):
    deployment_id: str


class ModelValidateRequest(BaseModel):
    """Request payload for Hugging Face model validation."""

    hf_repo: str
    revision: str | None = None


class ModelResponse(BaseModel):
    model: ModelRecord


class ModelsResponse(BaseModel):
    models: list[ModelRecord]


class DeploymentResponse(BaseModel):
    deployment: DeploymentRecord


class ValidationResponse(BaseModel):
    """Response payload for compatibility validation."""

    report: ValidationReport
