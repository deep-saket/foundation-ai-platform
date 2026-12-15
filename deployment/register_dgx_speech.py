"""Enroll the configured CPU speech models in the existing DGX registry."""

from llm_platform.bootstrap import PlatformApplicationBuilder
from llm_platform.schemas.enums import Capability, DeploymentStatus, EngineType
from llm_platform.schemas.registry import (
    DeploymentCreateRequest,
    ModelRegistrationRequest,
)
from llm_platform.serving.speech_worker import SpeechWorkerConfig


def main() -> None:
    """Register and attach both models without duplicating Ready deployments."""
    app = PlatformApplicationBuilder().build_from_file()
    endpoint = app.config.serving.speech.base_url
    if not endpoint:
        raise ValueError("Configure serving.speech.base_url before enrolling speech models.")
    config = SpeechWorkerConfig.load()
    for name, version, capability, family in (
        (config.vad_name, config.vad_version, Capability.VOICE_ACTIVITY_DETECTION, "silero"),
        (config.asr_name, config.asr_revision, Capability.TRANSCRIPTION, "whisper"),
    ):
        service = app.model_management_service
        model = next((
            item for item in service.list_models()
            if (item.name, item.version, item.engine) == (name, version, EngineType.SPEECH_HTTP)
        ), None)
        if model is None:
            model = service.register_model(ModelRegistrationRequest(
                name=name, version=version, family=family, engine=EngineType.SPEECH_HTTP,
                capabilities=[capability], memory_requirement_gb=1, ownership="platform",
            ))
        if not any(
            deployment.model_id == model.id and deployment.endpoint == endpoint
            and deployment.status == DeploymentStatus.READY
            for deployment in app.registry.list_deployments()
        ):
            service.deploy_model(DeploymentCreateRequest(model_id=model.id, endpoint=endpoint, placement="cpu"))


if __name__ == "__main__":
    main()
