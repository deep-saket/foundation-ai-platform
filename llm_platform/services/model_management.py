"""Model registry and deployment orchestration.

This service coordinates validation, registry persistence, serving backend
deployment, and lifecycle state initialization. It is intentionally thin and
depends only on interfaces so it can be reused with different databases and
serving engines.
"""

from __future__ import annotations

from llm_platform.interfaces.compatibility import ICompatibilityChecker
from llm_platform.interfaces.lifecycle import ILifecycleManager
from llm_platform.interfaces.model_server import IModelServer
from llm_platform.interfaces.registry import IRegistry
from llm_platform.interfaces.speech_server import ISpeechServer
from llm_platform.schemas.enums import DeploymentStatus, EngineType, ModelStatus
from llm_platform.schemas.modalities import deployment_modalities
from llm_platform.schemas.registry import (
    DeploymentCreateRequest,
    DeploymentRecord,
    ModelRecord,
    ModelRegistrationRequest,
)
from llm_platform.utils.errors import ValidationError


class ModelManagementService:
    """Coordinate registry, compatibility, serving, and lifecycle concerns."""

    def __init__(
        self,
        registry: IRegistry,
        model_server: IModelServer,
        compatibility_checker: ICompatibilityChecker,
        lifecycle_manager: ILifecycleManager,
        speech_server: ISpeechServer | None = None,
    ) -> None:
        """Initialize the model management service.

        Args:
            registry: Registry service boundary.
            model_server: Serving backend used to deploy and unload models.
            compatibility_checker: Validation layer for model and deployment
                requests.
            lifecycle_manager: Lifecycle manager used to initialize deployment
                state.
            speech_server: Optional adapter for externally hosted speech models.
        """
        self._registry = registry
        self._model_server = model_server
        self._compatibility_checker = compatibility_checker
        self._lifecycle_manager = lifecycle_manager
        self._speech_server = speech_server

    def register_model(self, request: ModelRegistrationRequest) -> ModelRecord:
        """Validate and register a model.

        Args:
            request: Model registration payload.

        Returns:
            Persisted model metadata.
        """
        model = ModelRecord(**request.model_dump())
        self._compatibility_checker.validate_model(model)
        return self._registry.register_model(request)

    def deploy_model(self, request: DeploymentCreateRequest) -> DeploymentRecord:
        """Deploy a registered model through the configured serving backend.

        Args:
            request: Deployment request containing endpoint and placement hints.

        Returns:
            Ready deployment metadata suitable for routing.
        """
        model = self._registry.get_model(request.model_id)
        self._compatibility_checker.validate_deployment(model, request)
        if model.engine == EngineType.SPEECH_HTTP:
            if self._speech_server is None:
                raise ValidationError("Speech serving is not configured.")
            deployment = self._speech_server.deploy(model, request)
        else:
            profile = deployment_modalities(request.metadata)
            if not all(inputs <= self._model_server.chat_input_modalities for inputs in profile.inputs):
                raise ValidationError("The configured serving adapter does not support the declared chat inputs.")
            deployment = self._model_server.deploy(model, request)
        deployment = deployment.model_copy(update={"status": DeploymentStatus.READY})
        self._registry.update_deployment(deployment)
        self._registry.upsert_lifecycle(self._lifecycle_manager.initialize(deployment))
        updated_model = model.model_copy(update={"status": ModelStatus.DEPLOYED})
        self._registry.update_model(updated_model)
        return deployment

    def unload_model(self, deployment_id: str) -> DeploymentRecord:
        """Unload a deployment from the active serving backend.

        Args:
            deployment_id: Platform deployment identifier.

        Returns:
            Updated deployment record marked as unloaded.
        """
        deployment = self._registry.get_deployment(deployment_id)
        if deployment.engine != EngineType.SPEECH_HTTP:
            self._model_server.unload(deployment_id)
        deployment = deployment.model_copy(update={"status": DeploymentStatus.UNLOADED})
        return self._registry.update_deployment(deployment)

    def list_models(self) -> list[ModelRecord]:
        """List registered models."""
        return self._registry.list_models()

    def get_model(self, model_id: str) -> ModelRecord:
        """Get a single registered model by id."""
        return self._registry.get_model(model_id)
