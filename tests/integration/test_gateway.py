from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from llm_platform.bootstrap import PlatformApplicationBuilder
from llm_platform.database.models import Base
from llm_platform.database.session import DatabaseSessionManager
from llm_platform.gateway.app import create_app
from llm_platform.schemas.config import DatabaseConfig, GatewayConfig, PlatformConfig


def test_gateway_register_deploy_and_chat_flow(tmp_path):
    database_path = tmp_path / "platform.db"
    config = PlatformConfig(database=DatabaseConfig(engine="sqlite", path=str(database_path)))
    session_manager = DatabaseSessionManager(config.database)
    Base.metadata.create_all(session_manager.engine)
    app = create_app(PlatformApplicationBuilder().build_from_config(config))
    client = TestClient(app)

    register_response = client.post(
        "/models/register",
        json={
            "name": "chat-model",
            "version": "1.0.0",
            "family": "qwen",
            "engine": "vllm",
            "capabilities": ["chat"],
            "memory_requirement_gb": 24,
            "ownership": "platform",
        },
    )
    assert register_response.status_code == 201
    model_id = register_response.json()["model"]["id"]

    deploy_response = client.post(
        "/models/deploy",
        json={"model_id": model_id, "endpoint": "http://localhost:8001", "engine": "vllm"},
    )
    assert deploy_response.status_code == 201

    chat_response = client.post(
        "/chat/completions",
        json={"capability": "chat", "messages": [{"role": "user", "content": "hello"}]},
    )
    assert chat_response.status_code == 200
    assert chat_response.json()["status"] == "accepted"
    assert Path(database_path).exists()


def test_gateway_api_key_protects_non_health_routes(monkeypatch):
    monkeypatch.setenv("LLM_PLATFORM_API_KEY", "secret")
    config = PlatformConfig(
        gateway=GatewayConfig(host="0.0.0.0"),
        database=DatabaseConfig(engine="memory"),
    )
    client = TestClient(create_app(PlatformApplicationBuilder().build_from_config(config)))

    assert client.get("/health").status_code == 200
    assert client.get("/models").status_code == 401
    assert client.get("/models", headers={"Authorization": "Bearer secret"}).status_code == 200


def test_chat_rejects_unsupported_streaming_and_unknown_fields(tmp_path):
    config = PlatformConfig(database=DatabaseConfig(engine="sqlite", path=str(tmp_path / "platform.db")))
    client = TestClient(create_app(PlatformApplicationBuilder().build_from_config(config)))

    streaming = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}], "stream": True},
    )
    legacy_password = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hello"}], "password": "secret"},
    )

    assert streaming.status_code == 422
    assert legacy_password.status_code == 422
