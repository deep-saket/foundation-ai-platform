"""Ready-only speech routing, inference, and content-free telemetry."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from datetime import UTC, datetime
from time import perf_counter
from uuid import uuid4

from starlette.concurrency import run_in_threadpool

from llm_platform.interfaces.lifecycle import ILifecycleManager
from llm_platform.interfaces.registry import IRegistry
from llm_platform.interfaces.router import IRouter
from llm_platform.interfaces.speech_server import ISpeechServer, ISpeechSession
from llm_platform.interfaces.telemetry import ITelemetryProvider
from llm_platform.schemas.enums import (
    Capability,
    DeploymentStatus,
    EngineType,
    LifecycleState,
    ModelStatus,
)
from llm_platform.schemas.modalities import deployment_modalities
from llm_platform.schemas.realtime_speech import REALTIME_PROFILES
from llm_platform.schemas.registry import DeploymentRecord, LifecycleRecord, ModelRecord
from llm_platform.schemas.runtime_metadata import LFMDeclaration
from llm_platform.schemas.routing import RouteDecision, RouteRequest
from llm_platform.schemas.speech import (
    SPEECH_OUTPUTS,
    SpeechRequest,
    SpeechResponse,
    Transcription,
    TranscriptionRequest,
    VoiceActivity,
)
from llm_platform.schemas.telemetry import TelemetryEvent
from llm_platform.services.concurrency import ConcurrencyTracker
from llm_platform.utils.errors import BackendError, RoutingError


@dataclass(frozen=True, slots=True)
class SpeechTarget:
    """A route and its resolved records."""

    route: RouteDecision
    deployment: DeploymentRecord
    model: ModelRecord
    lifecycle: LifecycleRecord | None


class SpeechService:
    """Run speech requests without invoking the chat cold-start workflow."""

    def __init__(
        self,
        registry: IRegistry,
        router: IRouter,
        lifecycle_manager: ILifecycleManager,
        telemetry_provider: ITelemetryProvider,
        concurrency_tracker: ConcurrencyTracker,
        server: ISpeechServer,
    ) -> None:
        self._registry = registry
        self._router = router
        self._lifecycle = lifecycle_manager
        self._telemetry = telemetry_provider
        self._concurrency = concurrency_tracker
        self._server = server

    def runtime_metadata(self, deployment: DeploymentRecord) -> LFMDeclaration | None:
        """Optional worker protocol; older adapters remain compatible."""
        probe = getattr(self._server, "runtime_metadata", None)
        return probe(deployment) if callable(probe) else None

    async def detect(self, request: SpeechRequest) -> SpeechResponse[VoiceActivity]:
        """Route a clip to a voice activity detection deployment."""
        return await self._run(
            request, Capability.VOICE_ACTIVITY_DETECTION, SpeechResponse[VoiceActivity],
            lambda deployment: self._server.detect(deployment, request),
        )

    async def transcribe(self, request: TranscriptionRequest) -> SpeechResponse[Transcription]:
        """Route a clip to a speech-to-text deployment."""
        return await self._run(
            request, Capability.TRANSCRIPTION, SpeechResponse[Transcription],
            lambda deployment: self._server.transcribe(deployment, request),
        )

    async def _run[T: (VoiceActivity, Transcription)](
        self,
        request: SpeechRequest,
        capability: Capability,
        response_type: type[SpeechResponse[T]],
        invoke: Callable[[DeploymentRecord], T],
    ) -> SpeechResponse[T]:
        targets = self._targets(capability, request.deployment_id)
        primary = None
        for attempt in range(2):
            target = self._choose(capability, targets)
            targets.pop(target.deployment.deployment_id)
            if primary:
                target.route.reason = "Speech fallback after backend failure"
            request_id = str(uuid4())
            started = perf_counter()
            failure = None
            previous_failure = primary
            self.begin(target)
            try:
                result = await run_in_threadpool(invoke, target.deployment)
                return response_type(request_id=request_id, route=target.route, result=result)
            except Exception as error:
                failure = type(error).__name__
                if not isinstance(error, BackendError) or request.deployment_id or attempt or not targets:
                    raise
                primary = target.deployment.deployment_id
            finally:
                self.finish(target, request_id, started, failure, previous_failure)
        raise RoutingError("Speech routing exhausted its fallback.")

    def realtime_target(self, capability: Capability, deployment_id: str | None) -> SpeechTarget:
        """Resolve an exact or automatic session target before streaming starts."""
        return self._choose(capability, self._targets(capability, deployment_id))

    def session(self, target: SpeechTarget, capability: Capability, *, system_prompt: str | None = None) -> AbstractAsyncContextManager[ISpeechSession]:
        """Return a connection context for the selected speech worker."""
        if system_prompt is not None:
            return self._server.session(target.deployment, capability, system_prompt=system_prompt)
        return self._server.session(target.deployment, capability)

    def _targets(self, capability: Capability, deployment_id: str | None) -> dict[str, SpeechTarget]:
        models = {
            model.id: model for model in self._registry.list_models()
            if model.engine == EngineType.SPEECH_HTTP and capability in model.capabilities
            and model.status in {ModelStatus.REGISTERED, ModelStatus.DEPLOYED}
        }
        route_request = self._route_request(capability)
        targets = {}
        for record in self._registry.list_deployments():
            if not (
                record.model_id in models and record.engine == EngineType.SPEECH_HTTP
                and record.status == DeploymentStatus.READY
                and (deployment_id is None or record.deployment_id == deployment_id)
                and deployment_modalities(record.metadata).supports(
                    route_request.input_modalities, route_request.output_modality
                )
            ):
                continue
            lifecycle = self._registry.get_lifecycle(record.deployment_id)
            if lifecycle and lifecycle.state == LifecycleState.FAILED:
                continue
            route = RouteDecision(model_id=record.model_id, deployment_id=record.deployment_id,
                                  endpoint=record.endpoint, capability=capability, reason="Ready speech target")
            targets[record.deployment_id] = SpeechTarget(route, record, models[record.model_id], lifecycle)
        if not targets:
            raise RoutingError(f"No Ready speech deployment for {capability}.")
        return targets

    @staticmethod
    def _route_request(capability: Capability) -> RouteRequest:
        inputs, output = REALTIME_PROFILES.get(capability, ({"audio"}, SPEECH_OUTPUTS.get(capability, "")))
        return RouteRequest(capability=capability, input_modalities=frozenset(inputs), output_modality=output)

    def _choose(self, capability: Capability, targets: dict[str, SpeechTarget]) -> SpeechTarget:
        route = self._router.route(
            self._route_request(capability), list({target.model.id: target.model for target in targets.values()}.values()),
            [target.deployment for target in targets.values()],
            [target.lifecycle for target in targets.values() if target.lifecycle],
        )
        if not route.deployment_id or route.deployment_id not in targets:
            raise RoutingError("Speech routing did not resolve a Ready deployment.")
        target = targets[route.deployment_id]
        return SpeechTarget(route, target.deployment, target.model, target.lifecycle)

    def begin(self, target: SpeechTarget) -> None:
        """Mark a resolved deployment active for lifecycle accounting."""
        self._registry.upsert_lifecycle(
            self._lifecycle.touch(target.lifecycle) if target.lifecycle else self._lifecycle.initialize(target.deployment)
        )
        self._concurrency.increment(target.deployment.deployment_id)

    def finish(
        self, target: SpeechTarget, request_id: str, started: float, failure: str | None, escalated_from: str | None = None
    ) -> None:
        """Release the in-flight counter and record metadata without media or text."""
        self._concurrency.decrement(target.deployment.deployment_id)
        elapsed = (perf_counter() - started) * 1000
        self._telemetry.emit(TelemetryEvent(
            request_id=request_id,
            deployment_id=target.deployment.deployment_id,
            model_name=target.model.name,
            latency_ms=elapsed,
            e2e_latency_ms=elapsed,
            error=failure,
            timestamp=datetime.now(UTC),
            metadata={"capability": str(target.route.capability), "reason": target.route.reason,
                      "input_modalities": sorted(self._route_request(Capability(target.route.capability)).input_modalities),
                      "escalated_from": escalated_from},
        ))
