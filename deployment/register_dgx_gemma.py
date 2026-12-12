"""Apply migrations and register the DGX Compose service with the gateway."""

import os

from llm_platform.bootstrap import PlatformApplicationBuilder
from llm_platform.schemas.enums import DeploymentStatus
from llm_platform.schemas.modalities import ModalityProfile
from llm_platform.schemas.registry import DeploymentCreateRequest, ModelRegistrationRequest
from scripts.bootstrap import run_migrations


def main() -> None:
    """Register the configured Gemma endpoint once per registry volume."""
    model_name = os.environ["GEMMA_MODEL_ID"]
    revision = os.environ["GEMMA_MODEL_REVISION"]
    endpoint = os.environ["LLM_PLATFORM__SERVING__VLLM__BASE_URL"]
    run_migrations()
    platform = PlatformApplicationBuilder().build_from_file()
    service = platform.model_management_service
    inputs = [frozenset({"text"})]
    for modality in ("image", "audio"):
        if int(os.environ.get(f"DGX_{modality.upper()}_LIMIT", "0")) > 0:
            inputs.append(frozenset({"text", modality}))
    modalities = ModalityProfile(inputs=inputs).model_dump(mode="json")
    model = next(
        (item for item in service.list_models() if item.name == model_name and item.version == revision),
        None,
    )
    if model is None:
        model = service.register_model(
            ModelRegistrationRequest(
                name=model_name,
                version=revision,
                family="gemma",
                engine="vllm",
                capabilities=["chat"],
                memory_requirement_gb=16,
                ownership="platform",
            )
        )

    for deployment in platform.registry.list_deployments():
        if (
            deployment.model_id == model.id and deployment.endpoint == endpoint
            and deployment.status == DeploymentStatus.READY and deployment.metadata.get("is_permanent")
        ):
            platform.registry.update_deployment(deployment.model_copy(update={
                "metadata": {**deployment.metadata, "modalities": modalities},
            }))
            return

    service.deploy_model(
        DeploymentCreateRequest(
            model_id=model.id,
            endpoint=endpoint,
            engine="vllm",
            metadata={"remote_model_name": model_name, "is_permanent": True, "modalities": modalities},
        )
    )


if __name__ == "__main__":
    main()
