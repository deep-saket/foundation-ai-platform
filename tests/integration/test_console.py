from unittest.mock import patch

from fastapi.testclient import TestClient

from llm_platform.bootstrap import PlatformApplicationBuilder
from llm_platform.gateway.app import create_app
from llm_platform.schemas.config import DatabaseConfig, PlatformConfig
from llm_platform.schemas.registry import DeploymentCreateRequest, ModelRegistrationRequest
from llm_platform.utils.errors import BackendError


def test_console_exact_deployment_and_escalation(monkeypatch):
    monkeypatch.setenv("LLM_PLATFORM_API_KEY", "local-console-key")
    app = PlatformApplicationBuilder().build_from_config(PlatformConfig(database=DatabaseConfig(engine="memory")))
    deployments = []
    for name in ("Primary", "Secondary"):
        model = app.model_management_service.register_model(ModelRegistrationRequest(
            name=name, version="1", family="test", engine="vllm", capabilities=["chat"],
            memory_requirement_gb=1, ownership="test", metadata={"private": "catalog metadata"},
        ))
        deployments.append(app.model_management_service.deploy_model(
            DeploymentCreateRequest(model_id=model.id, endpoint=f"http://{name.lower()}:8000")
        ).deployment_id)
    primary, secondary = deployments
    called = []

    def generate(deployment, request):
        called.append(deployment.deployment_id)
        assert request.messages[0].content == "private test prompt"
        if deployment.deployment_id == primary:
            raise BackendError("connection failed")
        return "private test reply"

    client = TestClient(create_app(app))
    headers = {"Authorization": "Bearer local-console-key"}
    assert client.get("/ui/").status_code == 200
    assert client.get("/ui/app.js").status_code == 200
    assert client.get("/v1/console/overview").status_code == 401
    assert client.get("/v1/console/overview?limit=201", headers=headers).status_code == 422
    payload = {"primary_id": primary, "secondary_id": secondary, "mode": "on_error",
               "request": {"capability": "chat", "messages": [{"role": "user", "content": "private test prompt"}]}}
    with patch.object(app.model_server, "generate", generate):
        response = client.post("/v1/console/runs", headers=headers, json=payload)
        assert response.status_code == 200
        result = response.json()
        assert result["escalated"] is True
        assert result["attempts"][0]["error"]
        assert result["attempts"][1]["message"] == "private test reply"
        assert called == deployments
        payload.update(mode="compare", primary_id=secondary, secondary_id=primary)
        compare = client.post("/v1/console/runs", headers=headers, json=payload).json()
        assert compare["escalated"] is False
        assert len(compare["attempts"]) == 2
        assert called == [primary, secondary, secondary, primary]

    overview = client.get("/v1/console/overview", headers=headers)
    assert overview.status_code == 200
    assert "private" not in overview.text
    data = overview.json()
    assert len(data["deployments"]) == 2
    assert any(event["escalated_from"] == primary for event in data["events"])
    assert any(event["error"] == "BackendError" for event in data["events"])

    app.model_management_service.unload_model(secondary)
    payload.update(mode="single", primary_id=secondary)
    response = client.post("/v1/console/runs", headers=headers, json=payload)
    assert response.status_code == 400
