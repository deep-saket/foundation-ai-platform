"""Attach models advertised by the optional DGX CPU speech worker."""

from llm_platform.bootstrap import PlatformApplicationBuilder
from llm_platform.schemas.enums import DeploymentStatus, EngineType
from llm_platform.schemas.registry import (
    DeploymentCreateRequest,
    ModelRegistrationRequest,
)
from llm_platform.serving.speech_cpu import CPUCatalog


def main() -> None:
    """Enroll validated model bindings without replacing other deployments."""
    app = PlatformApplicationBuilder().build_from_file()
    endpoint = "http://speech-cpu:8000"
    service = app.model_management_service
    for entry in CPUCatalog.load().models:
        model = next((model for model in service.list_models() if (model.name, model.version, model.engine) ==
                      (entry.name, entry.version, EngineType.SPEECH_HTTP)), None)
        if not model:
            model = service.register_model(ModelRegistrationRequest(
                name=entry.name, version=entry.version, family=entry.family, engine=EngineType.SPEECH_HTTP,
                capabilities=list(entry.capabilities), memory_requirement_gb=1, ownership="platform",
            ))
        if not any(deployment.model_id == model.id and deployment.endpoint == endpoint
                   and deployment.status == DeploymentStatus.READY for deployment in app.registry.list_deployments()):
            service.deploy_model(DeploymentCreateRequest(model_id=model.id, endpoint=endpoint, placement="cpu"))


if __name__ == "__main__":
    main()
