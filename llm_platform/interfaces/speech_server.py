"""Serving contract for independently deployed speech workers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import AbstractAsyncContextManager

from llm_platform.schemas.enums import Capability
from llm_platform.schemas.registry import (
    DeploymentCreateRequest,
    DeploymentRecord,
    ModelRecord,
)
from llm_platform.schemas.speech import (
    SpeechRequest,
    Transcription,
    TranscriptionRequest,
    VoiceActivity,
)


class ISpeechSession(ABC):
    """Bidirectional worker connection carrying serialized protocol events."""

    @abstractmethod
    async def send(self, message: str) -> None:
        """Send one validated event."""

    @abstractmethod
    async def receive(self) -> str | bytes:
        """Receive one worker event."""


class ISpeechServer(ABC):
    """Attach externally hosted speech models and run clip inference."""

    @abstractmethod
    def deploy(self, model: ModelRecord, request: DeploymentCreateRequest) -> DeploymentRecord:
        """Validate a worker binding and return its normalized registry record."""

    @abstractmethod
    def detect(self, deployment: DeploymentRecord, request: SpeechRequest) -> VoiceActivity:
        """Detect speech intervals for the selected deployment."""

    @abstractmethod
    def transcribe(self, deployment: DeploymentRecord, request: TranscriptionRequest) -> Transcription:
        """Recognize speech for the selected deployment."""

    @abstractmethod
    def session(
        self, deployment: DeploymentRecord, capability: Capability, *, system_prompt: str | None = None
    ) -> AbstractAsyncContextManager[ISpeechSession]:
        """Connect a new realtime session to a validated worker binding."""
