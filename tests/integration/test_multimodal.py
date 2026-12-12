"""Multimodal contract and routing regression tests."""

import base64
import io
import wave
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from llm_platform.bootstrap import PlatformApplicationBuilder
from llm_platform.gateway.app import create_app
from llm_platform.schemas.config import DatabaseConfig, PlatformConfig
from llm_platform.schemas.registry import DeploymentCreateRequest, ModelRegistrationRequest
from llm_platform.utils.errors import BackendError

PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jDioAAAAASUVORK5CYII="


def image():
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG}}


def audio(seconds=1):
    data = io.BytesIO()
    with wave.open(data, "wb") as stream:
        stream.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        stream.writeframes(b"\0\0" * 8000 * seconds)
    return {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64," + base64.b64encode(data.getvalue()).decode()}}


def payload(*parts):
    return {"messages": [{"role": "user", "content": [*parts, {"type": "text", "text": "Describe this"}]}]}


@pytest.fixture
def platform_client():
    platform = PlatformApplicationBuilder().build_from_config(PlatformConfig(database=DatabaseConfig(engine="memory")))
    ids = []
    for name, metadata in (
        ("text-only", {}),
        ("multimodal", {"modalities": {"inputs": [["text"], ["text", "image"], ["text", "audio"]], "outputs": ["text"]}}),
    ):
        model = platform.model_management_service.register_model(ModelRegistrationRequest(
            name=name, version="1", family="test", engine="vllm", capabilities=["chat"],
            memory_requirement_gb=1, ownership="test",
        ))
        ids.append(platform.model_management_service.deploy_model(DeploymentCreateRequest(
            model_id=model.id, endpoint=f"http://{name}:8000", metadata=metadata,
        )).deployment_id)
    return platform, TestClient(create_app(platform)), *ids


@pytest.mark.parametrize(("part", "kind"), [(image, "image"), (audio, "audio")])
def test_chat_routes_media_only_to_eligible_deployment(platform_client, part, kind):
    platform, client, text_id, media_id = platform_client
    body = payload(part())
    body["model"] = "text-only"
    with patch.object(platform.model_server, "generate", return_value="A result") as generate:
        response = client.post("/v1/chat/completions", json=body)
        assert response.status_code == 200
        deployment, request = generate.call_args.args
        assert deployment.deployment_id == media_id
        assert request.input_modalities == {"text", kind}
        assert request.messages[0].model_dump() == body["messages"][0]
        rejected = client.post("/v1/console/runs", json={
            "primary_id": media_id, "secondary_id": text_id, "mode": "on_error", "request": body,
        })
        assert rejected.status_code == 400
        assert generate.call_count == 1
    overview = client.get("/v1/console/overview").json()
    assert overview["events"][0]["input_modalities"] == sorted({"text", kind})
    assert "base64" not in str(overview)


@pytest.mark.parametrize("parts", [
    ({"type": "image_url", "image_url": {"url": "https://example.invalid/image.png"}},),
    ({"type": "image_url", "image_url": {"url": "data:image/png;base64,not_image"}},),
    (audio(31),),
    (image(), audio()),
])
def test_invalid_attachments_are_rejected_without_echo(platform_client, parts):
    platform, client, _, _ = platform_client
    with patch.object(platform.model_server, "generate") as generate:
        response = client.post("/v1/chat/completions", json=payload(*parts))
        assert response.status_code == 422
        assert "not_image" not in response.text
        assert "base64," not in response.text
        generate.assert_not_called()


def test_text_only_deployment_cannot_receive_audio(platform_client):
    platform, client, text_id, media_id = platform_client
    platform.model_management_service.unload_model(media_id)
    with patch.object(platform.model_server, "generate") as generate:
        assert client.post("/v1/chat/completions", json=payload(audio())).status_code == 400
        assert client.post("/v1/console/runs", json={
            "primary_id": text_id, "request": payload(audio()),
        }).status_code == 400
        generate.assert_not_called()


def test_media_escalates_to_a_compatible_ready_deployment(platform_client):
    platform, client, _, primary = platform_client
    deployment = platform.registry.get_deployment(primary)
    secondary = platform.model_management_service.deploy_model(DeploymentCreateRequest(
        model_id=deployment.model_id, endpoint="http://secondary:8000", metadata=deployment.metadata,
    )).deployment_id
    with patch.object(platform.model_server, "generate", side_effect=[BackendError("offline"), "red"]) as generate:
        response = client.post("/v1/console/runs", json={
            "primary_id": primary, "secondary_id": secondary, "mode": "on_error", "request": payload(image()),
        })
    assert response.status_code == 200
    assert response.json()["escalated"]
    assert response.json()["attempts"][1]["message"] == "red"
    assert [call.args[0].deployment_id for call in generate.call_args_list] == [primary, secondary]
    assert all(call.args[1].input_modalities == {"text", "image"} for call in generate.call_args_list)
