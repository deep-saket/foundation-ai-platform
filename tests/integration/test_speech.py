"""Exercise the speech API and HTTP adapter without models or a GPU."""

import base64
import io
import json
import wave
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from llm_platform.bootstrap import PlatformApplicationBuilder
from llm_platform.gateway.app import create_app
from llm_platform.schemas.config import (
    DatabaseConfig,
    PlatformConfig,
    ServingConfig,
    SpeechBackendConfig,
)
from llm_platform.serving.speech_client import SpeechHTTPModelServer

ENDPOINT = "http://speech.internal:8000"
VAD = "voice_activity_detection"
ASR = "transcription"


def wav(seconds: int = 1) -> dict[str, str]:
    stream = io.BytesIO()
    with wave.open(stream, "wb") as file:
        file.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        file.writeframes(b"\0\0" * 8000 * seconds)
    return {"url": "data:audio/wav;base64," + base64.b64encode(stream.getvalue()).decode()}


@pytest.fixture
def speech():
    config = PlatformConfig(
        database=DatabaseConfig(engine="memory"),
        serving=ServingConfig(speech=SpeechBackendConfig(base_url=ENDPOINT)),
    )
    app = PlatformApplicationBuilder().build_from_config(config)
    calls = []
    statuses = []

    def worker(request):
        assert request.url.host == "speech.internal"
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ready", "models": {
                "detector": VAD, "recognizer": ASR, "backup": ASR,
            }})
        if request.url.path == "/internal/speech/runtime-metadata":
            if request.url.params["model"] != "recognizer":
                return httpx.Response(404, json={"detail": "private worker error"})
            return httpx.Response(200, json={
                "protocol": "lfm-runtime-metadata-v1", "model": "recognizer",
                "public_presets": [ASR], "operations": {ASR: {"max_new_tokens": 161}},
            })
        body = json.loads(request.content)
        calls.append(body)
        if statuses:
            return httpx.Response(statuses.pop(0), json={"detail": "private data"})
        if request.url.path.endswith(VAD):
            assert body["model"] == "detector"
            return httpx.Response(200, json={"segments": [{"start": 0.25, "end": 0.75}]})
        assert request.url.path.endswith(ASR)
        assert body["model"] in {"recognizer", "backup"}
        return httpx.Response(200, json={"text": "private transcript", "language": body["language"] or "en"})

    adapter = SpeechHTTPModelServer(config.serving.speech, httpx.MockTransport(worker))
    with (
        patch.object(app.model_management_service, "_speech_server", adapter),
        patch.object(app.speech_service, "_server", adapter),
        TestClient(create_app(app)) as client,
    ):
        yield client, calls, statuses


def register(client, name, capability):
    response = client.post("/v1/models/register", json={
        "name": name, "version": "1", "family": "test", "engine": "speech-http",
        "capabilities": [capability], "memory_requirement_gb": 1, "ownership": "test",
    })
    assert response.status_code == 201
    return response.json()["model"]["id"]


def deploy(client, name, capability):
    response = client.post("/v1/models/deploy", json={
        "model_id": register(client, name, capability), "endpoint": ENDPOINT, "placement": "cpu",
    })
    assert response.status_code == 201
    return response.json()["deployment"]


def test_speech_separates_operations_and_emits_content_free_telemetry(speech):
    client, calls, _ = speech
    vad = deploy(client, "detector", VAD)
    asr = deploy(client, "recognizer", ASR)
    assert vad["metadata"]["modalities"] == {"inputs": [["audio"]], "outputs": ["speech_intervals"]}
    assert asr["metadata"]["modalities"] == {"inputs": [["audio"]], "outputs": ["text"]}
    body = {"audio": wav()}
    response = client.post("/v1/audio/vad", json=body)
    assert response.status_code == 200
    assert response.json()["result"] == {"segments": [{"start": 0.25, "end": 0.75}]}
    assert response.json()["route"]["deployment_id"] == vad["deployment_id"]
    response = client.post("/v1/audio/transcriptions", json={**body, "language": "en"})
    assert response.status_code == 200
    assert response.json()["result"] == {"text": "private transcript", "language": "en"}
    assert response.json()["route"]["deployment_id"] == asr["deployment_id"]
    assert [call["model"] for call in calls] == ["detector", "recognizer"]
    overview = client.get("/v1/console/overview")
    assert overview.json()["events"][0]["input_modalities"] == ["audio"]
    assert "private transcript" not in overview.text and "base64," not in overview.text
    assert client.post("/v1/chat/completions", json={
        "capability": ASR, "messages": [{"role": "user", "content": "text"}],
    }).status_code == 400


def test_speech_rejects_invalid_input_and_wrong_worker_before_inference(speech):
    client, calls, _ = speech
    model_id = register(client, "detector", VAD)
    for endpoint in ("http://another-worker", ENDPOINT):
        response = client.post("/v1/models/deploy", json={
            "model_id": model_id if endpoint != ENDPOINT else register(client, "unavailable", VAD),
            "endpoint": endpoint,
        })
        assert response.status_code == 400
    for audio in (wav(31), {"url": "data:audio/wav;base64,secret"}, {"url": "http://private/clip.wav"}):
        response = client.post("/v1/audio/vad", json={"audio": audio})
        assert response.status_code == 422
        assert audio["url"] not in response.text
    assert not calls


def test_speech_fallback_respects_capability_and_exact_selection(speech):
    client, calls, statuses = speech
    deploy(client, "detector", VAD)
    asr = deploy(client, "recognizer", ASR)
    deploy(client, "backup", ASR)
    body = {"audio": wav()}
    statuses.append(503)
    response = client.post("/v1/audio/transcriptions", json=body)
    assert response.status_code == 200
    assert response.json()["route"]["reason"] == "Speech fallback after backend failure"
    assert {call["model"] for call in calls} == {"recognizer", "backup"}
    assert client.get("/v1/console/overview").json()["events"][0]["escalated_from"]
    statuses.append(503)
    exact = {**body, "deployment_id": asr["deployment_id"]}
    assert client.post("/v1/audio/transcriptions", json=exact).status_code == 502
    assert len(calls) == 3
    assert client.post("/v1/audio/vad", json=exact).status_code == 400
    assert client.post("/v1/models/unload", json={"deployment_id": asr["deployment_id"]}).status_code == 200
    assert client.post("/v1/audio/transcriptions", json=exact).status_code == 400
    statuses.append(400)
    response = client.post("/v1/audio/transcriptions", json=body)
    assert response.status_code == 400
    assert "private data" not in response.text
    assert len(calls) == 4


def test_runtime_metadata_requires_auth_and_attestation(speech, monkeypatch):
    client, _, _ = speech
    target = deploy(client, "recognizer", ASR)
    unsupported = deploy(client, "backup", ASR)
    def path(deployment):
        return f"/v1/deployments/{deployment['deployment_id']}/runtime-metadata"

    monkeypatch.delenv("LLM_PLATFORM_API_KEY", raising=False)
    assert client.get(path(target)).status_code == 503
    monkeypatch.setenv("LLM_PLATFORM_API_KEY", "test-secret")
    assert client.get(path(target)).status_code == 401
    headers = {"Authorization": "Bearer test-secret"}
    response = client.get(path(target), headers=headers)
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert response.json()["operations"][ASR] == {
        "status": "verified", "system_prompt": "Perform ASR.",
        "defaults": {"max_new_tokens": 161},
    }
    response = client.get(path(unsupported), headers=headers)
    assert response.json()["operations"][ASR] == {
        "status": "unverified", "system_prompt": None, "defaults": {},
    }
    assert "private worker error" not in response.text
