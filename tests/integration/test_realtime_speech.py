"""Exercise realtime contracts without audio models, GPU, or Internet."""

import asyncio
import json
from contextlib import asynccontextmanager
from unittest.mock import patch

import httpx
import pytest
from fastapi import WebSocketDisconnect
from fastapi.testclient import TestClient
from websockets.asyncio.server import serve
from websockets.typing import Subprotocol

from llm_platform.bootstrap import PlatformApplicationBuilder
from llm_platform.gateway.app import create_app
from llm_platform.interfaces.speech_server import ISpeechSession
from llm_platform.schemas.config import (
    DatabaseConfig,
    PlatformConfig,
    ServingConfig,
    SpeechBackendConfig,
)
from llm_platform.schemas.enums import Capability
from llm_platform.schemas.realtime_speech import REALTIME_PROFILES, SPEECH_PROTOCOL
from llm_platform.schemas.registry import DeploymentRecord
from llm_platform.serving.speech_client import SpeechHTTPModelServer

ENDPOINT = "http://speech.test:8000"
KEY = "dummy-test-key"
HEADERS = {"Authorization": f"Bearer {KEY}"}
PATH = "/v1/audio/realtime"


class FakeSession(ISpeechSession):
    """In-memory worker with independent send and receive."""

    def __init__(self, output):
        self.output = output
        self.sent = []
        self.incoming = asyncio.Queue()
        self.incoming.put_nowait(output)

    async def send(self, message: str) -> None:
        event = json.loads(message)
        self.sent.append(event)
        if event["type"] == "end_input":
            self.incoming.put_nowait({"type": "done"})

    async def receive(self) -> str:
        return json.dumps(await self.incoming.get())


@pytest.fixture
def platform(monkeypatch):
    monkeypatch.setenv("LLM_PLATFORM_API_KEY", KEY)
    config = PlatformConfig(
        database=DatabaseConfig(engine="memory"),
        serving=ServingConfig(speech=SpeechBackendConfig(worker_urls=[ENDPOINT], max_sessions=1)),
    )
    app = PlatformApplicationBuilder().build_from_config(config)
    health = {"status": "ready", "models": {"test-model": list(REALTIME_PROFILES)}, "realtime_protocol": SPEECH_PROTOCOL}

    def health_handler(request):
        assert request.url.host == "speech.test"
        return httpx.Response(200, json=health)

    adapter = SpeechHTTPModelServer(config.serving.speech, httpx.MockTransport(health_handler))
    with (
        patch.object(app.model_management_service, "_speech_server", adapter),
        patch.object(app.speech_service, "_server", adapter),
        TestClient(create_app(app)) as client,
    ):
        yield app, client, adapter, health


def register(client, capabilities):
    response = client.post("/v1/models/register", headers=HEADERS, json={
        "name": "test-model", "version": "test", "engine": "speech-http", "family": "fake",
        "capabilities": capabilities, "memory_requirement_gb": 0, "ownership": "test",
    })
    assert response.status_code == 201
    return response.json()["model"]["id"]


def deploy(client, model_id, endpoint=ENDPOINT):
    return client.post("/v1/models/deploy", headers=HEADERS, json={"model_id": model_id, "endpoint": endpoint})


def start(socket, capability, deployment_id=None, key=KEY):
    socket.send_json({
        "type": "start", "capability": capability, "deployment_id": deployment_id, "api_key": key,
    })


@pytest.mark.parametrize(("capability", "event"), [
    ("streaming_vad", {"type": "speech", "state": "started", "offset_seconds": 0}),
    ("streaming_asr", {"type": "transcript", "text": "private hypothesis", "final": False}),
    ("turn_completion", {"type": "turn", "state": "complete"}),
    ("turn_projection", {"type": "turn", "state": "interruption", "confidence": 0.9}),
    ("streaming_tts", {"type": "audio_output", "data": "AAA="}),
    ("low_latency_tts", {"type": "audio_output", "data": "AAA="}),
    ("full_duplex_speech", {"type": "audio_output", "data": "AAA="}),
    ("speech_synthesis", {"type": "audio_output", "data": "AAA="}),
    ("spoken_reply", {"type": "audio_output", "data": "AAA="}),
])
def test_realtime_routes_all_profiles(platform, capability, event):
    app, client, adapter, _ = platform
    deployment = deploy(client, register(client, list(REALTIME_PROFILES))).json()["deployment"]
    holder = {}

    @asynccontextmanager
    async def worker(selected, mode):
        assert selected.deployment_id == deployment["deployment_id"] and mode == capability
        session = FakeSession(event)
        holder["worker"] = session
        yield session

    events = [{"type": "end_input"}]
    for input_type in sorted(REALTIME_PROFILES[capability][0]):
        events.insert(0, {"type": "text", "text": "private context"} if input_type == "text" else {
            "type": "audio", "data": "AAA=",
        })
    if capability == "turn_projection":
        events.insert(0, {"type": "audio", "data": "AAA=", "track": "assistant", "offset_samples": 640})
    events.insert(-1, {"type": "interrupt"})
    with patch.object(adapter, "session", worker), client.websocket_connect(PATH, [SPEECH_PROTOCOL]) as socket:
        start(socket, capability)
        assert socket.receive_json()["deployment_id"] == deployment["deployment_id"]
        assert app.chat_service.active_requests(deployment["deployment_id"]) == 1
        assert socket.receive_json() == event
        for packet in events:
            socket.send_json(packet)
        assert socket.receive_json() == {"type": "done"}
        with pytest.raises(WebSocketDisconnect) as closed:
            socket.receive_json()
        assert closed.value.code == 1000
    assert holder["worker"].sent == events
    assert app.chat_service.active_requests(deployment["deployment_id"]) == 0
    overview = client.get("/v1/console/overview", headers=HEADERS)
    assert overview.json()["events"][0]["capability"] == capability
    assert "private " not in overview.text and "AAA=" not in overview.text


def test_realtime_rejects_untrusted_connections_and_unavailable_workers(platform):
    _, client, _, health = platform
    catalog = client.get("/v1/audio/capabilities", headers=HEADERS).json()
    assert set(catalog["realtime"]) == set(REALTIME_PROFILES)
    assert catalog["deployments"] == []
    assert any(group["capabilities"] == ["spoken_reply"] and group["alternative"] is None
               for group in catalog["groups"])
    model = register(client, ["streaming_asr"])
    assert deploy(client, model, "http://another.test:8000").status_code == 400
    health["realtime_protocol"] = None
    assert deploy(client, model).status_code == 400
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect(PATH, [SPEECH_PROTOCOL], headers={"Origin": "https://another.test"}),
    ):
        pass
    for key, expected_reason in (("wrong", "Invalid gateway API key."), (KEY, "No Ready speech deployment")):
        with client.websocket_connect(PATH, [SPEECH_PROTOCOL]) as socket:
            start(socket, "streaming_asr", key=key)
            with pytest.raises(WebSocketDisconnect) as closed:
                socket.receive_json()
            assert closed.value.code == 1008 and expected_reason in closed.value.reason


def test_speech_discovery_returns_exact_registered_routes_not_worker_urls(platform):
    _, client, _, health = platform
    advertised = health["models"]["test-model"]
    advertised.append("transcription")
    model_id = register(client, ["transcription", "speech_synthesis", "spoken_reply"])
    deployment_id = deploy(client, model_id).json()["deployment"]["deployment_id"]
    response = client.get("/v1/audio/capabilities", headers=HEADERS)
    assert response.status_code == 200
    assert "speech.test" not in response.text
    [deployment] = response.json()["deployments"]
    assert deployment["deployment_id"] == deployment_id
    assert deployment["model_id"] == model_id
    assert deployment["registry_ready"] is True
    assert deployment["routes"] == {
        "transcription": {"method": "POST", "path": "/v1/audio/transcriptions", "inputs": ["audio"], "output": "text"},
        "speech_synthesis": {"method": "WS", "path": "/v1/audio/realtime", "inputs": ["text"], "output": "audio"},
        "spoken_reply": {"method": "WS", "path": "/v1/audio/realtime", "inputs": ["audio"], "output": "audio"},
    }


@pytest.mark.parametrize("bad_packet", [
    {"type": "audio", "data": "not base64"},
    {"type": "audio", "data": "AAA=", "track": "assistant", "offset_samples": 0},
    {"type": "text", "text": "not valid for ASR"},
    {"type": "audio_output", "data": "AAA="},
    {"type": "audio", "data": "A" * 24000},
])
def test_realtime_rejects_wrong_direction_and_invalid_frames(platform, bad_packet):
    _, client, adapter, _ = platform
    deploy(client, register(client, ["streaming_asr"]))

    @asynccontextmanager
    async def worker(*_):
        yield FakeSession({"type": "transcript", "text": "test", "final": True})

    with patch.object(adapter, "session", worker), client.websocket_connect(PATH, [SPEECH_PROTOCOL]) as socket:
        start(socket, "streaming_asr")
        socket.receive_json()
        socket.receive_json()
        socket.send_json(bad_packet)
        with pytest.raises(WebSocketDisconnect) as closed:
            socket.receive_json()
        assert closed.value.code == 1008


def test_worker_adapter_negotiates_protocol_on_real_transport():
    async def exercise():
        async def handler(connection):
            start = json.loads(await connection.recv())
            assert start == {"type": "start", "model": "test-model", "capability": "streaming_asr"}
            await connection.send('{"type":"ready"}')
            assert json.loads(await connection.recv()) == {"type": "end_input"}
            await connection.send('{"type":"done"}')

        async with serve(handler, "127.0.0.1", 0, subprotocols=[Subprotocol(SPEECH_PROTOCOL)]) as server:
            endpoint = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            adapter = SpeechHTTPModelServer(SpeechBackendConfig(worker_urls=[endpoint]))
            deployment = DeploymentRecord(model_id="model", engine="speech-http", endpoint=endpoint,
                                          metadata={"remote_model_name": "test-model"})
            async with adapter.session(deployment, Capability.STREAMING_ASR) as session:
                await session.send('{"type":"end_input"}')
                assert json.loads(await session.receive()) == {"type":"done"}

    try:
        asyncio.run(asyncio.wait_for(exercise(), 3))
    except PermissionError:
        pytest.skip("Local socket binding is restricted in this environment.")


def test_spoken_reply_controls_require_worker_attestation(platform):
    from llm_platform.schemas.enums import Capability
    from llm_platform.schemas.runtime_metadata import LFMDeclaration, LFMDefaults

    _, client, adapter, _ = platform
    deployment = deploy(client, register(client, list(REALTIME_PROFILES))).json()["deployment"]
    identifier = deployment["deployment_id"]
    path = f"/v1/deployments/{identifier}/runtime-metadata"
    payload = {"type": "start", "capability": "spoken_reply", "deployment_id": identifier,
               "api_key": KEY, "system_prompt": "Use this exact public test prompt."}
    with client.websocket_connect(PATH, [SPEECH_PROTOCOL]) as socket:
        socket.send_json(payload)
        with pytest.raises(WebSocketDisconnect) as closed:
            socket.receive_json()
        assert closed.value.code == 1008
    declaration = LFMDeclaration(model="test-model", operations={
        Capability.SPOKEN_REPLY: LFMDefaults(max_new_tokens=240),
    }, public_presets=[], spoken_reply_controls=True)
    worker_session = FakeSession({"type": "audio_output", "data": "AAA="})

    @asynccontextmanager
    async def worker(selected, capability, *, system_prompt):
        assert selected.deployment_id == identifier and capability == Capability.SPOKEN_REPLY
        assert system_prompt == payload["system_prompt"]
        yield worker_session

    with patch.object(adapter, "session", worker), patch.object(adapter, "runtime_metadata", return_value=declaration):
        assert client.get(path, headers=HEADERS).json()["operations"]["spoken_reply"]["supports_text_input"] is True
        with client.websocket_connect(PATH, [SPEECH_PROTOCOL]) as socket:
            socket.send_json(payload)
            ready = socket.receive_json()
            assert ready["system_prompt_source"] == "session"
            assert ready["supports_custom_system_prompt"] is True
            socket.send_json({"type": "text", "text": "Only the model sees this user text."})
            socket.send_json({"type": "end_input"})
            assert socket.receive_json()["type"] == "audio_output"
            assert socket.receive_json()["type"] == "done"
    overview = client.get("/v1/console/overview", headers=HEADERS)
    assert payload["system_prompt"] not in overview.text and "Only the model sees" not in overview.text
