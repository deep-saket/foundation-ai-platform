"""Register the verified LFM worker without loading model weights in the gateway."""

from llm_platform.bootstrap import PlatformApplicationBuilder
from llm_platform.schemas.enums import DeploymentStatus, EngineType
from llm_platform.schemas.registry import (
    DeploymentCreateRequest,
    ModelRegistrationRequest,
)
from llm_platform.serving.liquid_audio_worker import CAPABILITIES, LiquidAudioConfig


def main() -> None:
    """Attach the configured checkpoint once its private worker is ready."""
    config = LiquidAudioConfig.load()
    app = PlatformApplicationBuilder().build_from_file()
    service = app.model_management_service
    endpoint = "http://lfm-audio:8000"
    model = next((entry for entry in service.list_models() if (entry.name, entry.version, entry.engine)
                  == (config.name, config.revision, EngineType.SPEECH_HTTP)), None)
    if model is None:
        model = service.register_model(ModelRegistrationRequest(
            name=config.name, family="liquid-audio", version=config.revision, engine=EngineType.SPEECH_HTTP,
            capabilities=CAPABILITIES, memory_requirement_gb=config.memory_gb, ownership="platform",
        ))
    deployment = next((entry for entry in app.registry.list_deployments() if entry.model_id == model.id
                       and entry.endpoint == endpoint and entry.status == DeploymentStatus.READY), None)
    if deployment is None:
        deployment = service.deploy_model(DeploymentCreateRequest(model_id=model.id, endpoint=endpoint, placement="cuda"))
    print(f"{config.name}: {deployment.deployment_id}")


if __name__ == "__main__":
    main()
