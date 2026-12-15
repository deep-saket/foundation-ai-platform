"""Authenticated endpoints for clip-based speech operations."""

from typing import Annotated

from fastapi import APIRouter, Depends

from llm_platform.bootstrap import PlatformApplication
from llm_platform.gateway.dependencies import get_application
from llm_platform.gateway.routes import _translate_error
from llm_platform.schemas.realtime_speech import REALTIME_PROFILES, SpeechCatalog
from llm_platform.schemas.speech import (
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


@router.get("/capabilities")
def capabilities(app: Application) -> dict:
    """Describe session contracts and research candidates, without enrolling models."""
    catalog = ConfigLoader("FOUNDATION_SPEECH_CATALOG").load(app.config.serving.speech.catalog_path, SpeechCatalog)
    return {
        "realtime": {
            str(capability): {"inputs": sorted(inputs), "output": output}
            for capability, (inputs, output) in REALTIME_PROFILES.items()
        },
        "groups": catalog.groups,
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
