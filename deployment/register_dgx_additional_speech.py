"""Attach native candidate workers after their deployment smoke checks."""

import argparse

from llm_platform.bootstrap import PlatformApplicationBuilder
from llm_platform.schemas.enums import Capability, DeploymentStatus, EngineType
from llm_platform.schemas.registry import (
    DeploymentCreateRequest,
    ModelRegistrationRequest,
)
from llm_platform.serving.qwen_tts_worker import QwenTTSConfig
from llm_platform.serving.unified_asr import UnifiedCatalog
from llm_platform.serving.vap_worker import VAPConfig


def main() -> None:
    """Attach explicitly selected workers without starting a model runtime."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", choices=["unified-asr", "vap", "qwen-tts", "mimi", "moshi", "tts-bridge",
                                          "easy-turn", "personaplex"])
    parser.add_argument("--model", help="Attach only the named model")
    args = parser.parse_args()
    app = PlatformApplicationBuilder().build_from_file()
    service = app.model_management_service
    if args.worker == "unified-asr":
        records = [(model.name, model.family, model.revision, [Capability.TRANSCRIPTION, Capability.STREAMING_ASR], 6)
                   for model in UnifiedCatalog.load().models]
    elif args.worker == "vap":
        config = VAPConfig.load()
        records = [(config.name, "maai-vap", config.revision, [Capability.TURN_PROJECTION], 3)]
    elif args.worker == "qwen-tts":
        qwen = QwenTTSConfig.load()
        records = [(qwen.name, "qwen3-tts", qwen.revision, [Capability.STREAMING_TTS, Capability.LOW_LATENCY_TTS], 8)]
    elif args.worker == "tts-bridge":
        from llm_platform.serving.native_tts_bridge import NativeTTSCatalog

        if not args.model:
            parser.error("--model is required for tts-bridge")
        records = [(entry.name, entry.protocol, entry.revision, [Capability.STREAMING_TTS], 12)
                   for entry in NativeTTSCatalog.load().models if entry.name == args.model]
    elif args.worker == "easy-turn":
        from llm_platform.serving.easy_turn import EasyTurnConfig

        easy = EasyTurnConfig.load()
        records = [(easy.name, "easy-turn", easy.revision, [Capability.TURN_COMPLETION], 6)]
    elif args.worker == "personaplex":
        from llm_platform.serving.personaplex_worker import PersonaPlexConfig

        persona = PersonaPlexConfig.load()
        records = [(persona.name, persona.family, persona.revision, [Capability.FULL_DUPLEX_SPEECH], 22)]
    else:
        from llm_platform.serving.mimi_worker import MimiCatalog

        if not args.model:
            parser.error("--model is required for a Mimi worker")
        capability = Capability.TURN_PROJECTION if args.worker == "mimi" else Capability.FULL_DUPLEX_SPEECH
        records = [(entry.name, entry.family, entry.revision, [entry.capability],
                    20 if entry.capability == Capability.FULL_DUPLEX_SPEECH else 5)
                   for entry in MimiCatalog.load().models if entry.name == args.model and entry.capability == capability]
    if args.model:
        records = [record for record in records if record[0] == args.model]
    if not records:
        parser.error("No matching model in the worker catalog")
    endpoint = f"http://{args.worker}:8000"
    for name, family, revision, capabilities, memory in records:
        model = next((entry for entry in service.list_models() if (entry.name, entry.version, entry.engine)
                      == (name, revision, EngineType.SPEECH_HTTP)), None)
        if not model:
            model = service.register_model(ModelRegistrationRequest(
                name=name, family=family, version=revision, engine=EngineType.SPEECH_HTTP,
                capabilities=capabilities, memory_requirement_gb=memory, ownership="platform",
            ))
        if not any(deployment.model_id == model.id and deployment.endpoint == endpoint
                   and deployment.status == DeploymentStatus.READY for deployment in app.registry.list_deployments()):
            service.deploy_model(DeploymentCreateRequest(
                model_id=model.id, endpoint=endpoint,
                placement="cuda" if args.worker not in {"unified-asr", "vap"} else "cpu",
            ))


if __name__ == "__main__":
    main()
