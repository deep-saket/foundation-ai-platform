"""Authenticated endpoints for clip-based speech operations."""

from typing import Annotated

from fastapi import APIRouter, Depends

from llm_platform.bootstrap import PlatformApplication
from llm_platform.gateway.dependencies import get_application
from llm_platform.gateway.routes import _translate_error
from llm_platform.schemas.enums import (
    DeploymentStatus,
    EngineType,
    LifecycleState,
    ModelStatus,
)
from llm_platform.schemas.modalities import deployment_modalities
from llm_platform.schemas.realtime_speech import REALTIME_PROFILES, SpeechCatalog
from llm_platform.schemas.speech import (
    SPEECH_OUTPUTS,
    SpeechRequest,
    SpeechResponse,
    Transcription,
    TranscriptionRequest,
    VoiceActivity,
)
from llm_platform.utils.config_loader import ConfigLoader
from llm_platform.utils.errors import PlatformError

router = APIRouter(prefix="/v1/audio", tags=["speech"])
Application = Annotated[PlatformApplication, Depends(get_application)]


CLIP_ROUTES = {
    "voice_activity_detection": "/v1/audio/vad",
    "transcription": "/v1/audio/transcriptions",
}


def _speech_deployments(app: PlatformApplication) -> list[dict]:
    """List exact registry routes, without worker probes or private endpoint details."""
    models = {
        model.id: model for model in app.registry.list_models() if model.engine == EngineType.SPEECH_HTTP
    }
    deployments = []
    for deployment in app.registry.list_deployments():
        model = models.get(deployment.model_id)
        if model is None or deployment.engine != EngineType.SPEECH_HTTP:
            continue
        lifecycle = app.registry.get_lifecycle(deployment.deployment_id)
        modalities = deployment_modalities(deployment.metadata)
        routes = {}
        for capability in model.capabilities:
            if capability in REALTIME_PROFILES:
                inputs, output = REALTIME_PROFILES[capability]
                method, path = "WS", "/v1/audio/realtime"
            elif capability in SPEECH_OUTPUTS and capability in CLIP_ROUTES:
                inputs, output = {"audio"}, SPEECH_OUTPUTS[capability]
                method, path = "POST", CLIP_ROUTES[capability]
            else:
                continue
            if modalities.supports(frozenset(inputs), output):
                routes[capability] = {"method": method, "path": path, "inputs": sorted(inputs), "output": output}
        deployments.append({
            "deployment_id": deployment.deployment_id,
            "model_id": model.id,
            "model_name": model.name,
            "status": deployment.status,
            "lifecycle": lifecycle.state if lifecycle else None,
            "registry_ready": bool(routes) and deployment.status == DeploymentStatus.READY
            and model.status in {ModelStatus.REGISTERED, ModelStatus.DEPLOYED}
            and (lifecycle is None or lifecycle.state != LifecycleState.FAILED),
            "routes": routes,
        })
    return deployments


@router.get("/capabilities")
def capabilities(app: Application) -> dict:
    """Describe protocol contracts, research candidates and current registry bindings."""
    catalog = ConfigLoader("FOUNDATION_SPEECH_CATALOG").load(app.config.serving.speech.catalog_path, SpeechCatalog)
    return {
        "realtime": {
            str(capability): {"inputs": sorted(inputs), "output": output}
            for capability, (inputs, output) in REALTIME_PROFILES.items()
        },
        "groups": catalog.groups,
        "deployments": _speech_deployments(app),
    }


@router.post("/vad")
async def detect_voice(payload: SpeechRequest, app: Application) -> SpeechResponse[VoiceActivity]:
    """Find speech intervals in a PCM WAV clip."""
    try:
        return await app.speech_service.detect(payload)
    except PlatformError as error:
        raise _translate_error(error) from error


@router.post("/transcriptions")
async def transcribe(payload: TranscriptionRequest, app: Application) -> SpeechResponse[Transcription]:
    """Transcribe a PCM WAV clip using the selected speech deployment."""
    try:
        return await app.speech_service.transcribe(payload)
    except PlatformError as error:
        raise _translate_error(error) from error
