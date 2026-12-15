"""Enroll explicitly selected native ASR models after their workers are ready."""

import argparse

from llm_platform.bootstrap import PlatformApplicationBuilder
from llm_platform.schemas.enums import DeploymentStatus, EngineType
from llm_platform.schemas.registry import (
    DeploymentCreateRequest,
    ModelRegistrationRequest,
)
from llm_platform.serving.asr_bridge import ASRCatalog


def main() -> None:
    """Register exact pinned versions and attach them to a trusted bridge."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--endpoint", default="http://asr-bridge:8000")
    args = parser.parse_args()
    catalog = ASRCatalog.load()
    catalog.model_ids = args.ids
    app = PlatformApplicationBuilder().build_from_file()
    service = app.model_management_service
    for entry in catalog.selected().values():
        model = next((record for record in service.list_models() if (record.name, record.version, record.engine) ==
                      (entry.name, entry.version, EngineType.SPEECH_HTTP)), None)
        if model is None:
            model = service.register_model(ModelRegistrationRequest(
                name=entry.name, version=entry.version, family=entry.family, engine=EngineType.SPEECH_HTTP,
                capabilities=entry.capabilities, memory_requirement_gb=entry.memory_gb, ownership="platform",
            ))
        deployments = app.registry.list_deployments()
        if not any(record.model_id == model.id and record.endpoint == args.endpoint
                   and record.status == DeploymentStatus.READY for record in deployments):
            service.deploy_model(DeploymentCreateRequest(
                model_id=model.id, endpoint=args.endpoint, placement=entry.placement,
            ))


if __name__ == "__main__":
    main()
