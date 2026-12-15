"""Verify private CPU worker dispatch without importing native model runtimes."""

import base64
from threading import Lock
from unittest.mock import patch

from fastapi.testclient import TestClient

from llm_platform.schemas.realtime_speech import SPEECH_PROTOCOL
from llm_platform.serving.speech_cpu import CPUCatalog, create_app


class FakeCPUWorker:
    """Provide deterministic native output through the actual worker transport."""

    def __init__(self, catalog):
        self.models = {entry.name: entry for entry in catalog.models}
        self.locks = {name: Lock() for name in self.models}

    def synthesize(self, entry, text, cancelled):
        assert entry.adapter == "pocket"
        assert text == "Test audio."
        if not cancelled.is_set():
            yield b"\x01\x00" * 800


def test_cpu_worker_advertises_catalog_and_streams_bounded_pcm():
    catalog = CPUCatalog.load()
    tts = next(entry for entry in catalog.models if entry.adapter == "pocket")
    with patch("llm_platform.serving.speech_cpu.CPUWorker", FakeCPUWorker), TestClient(create_app()) as client:
        health = client.get("/health").json()
        assert health["realtime_protocol"] == SPEECH_PROTOCOL
        assert health["models"] == {entry.name: list(entry.capabilities) for entry in catalog.models}
        with client.websocket_connect("/internal/speech/realtime", subprotocols=[SPEECH_PROTOCOL]) as socket:
            socket.send_json({"type": "start", "model": tts.name, "capability": "low_latency_tts"})
            assert socket.receive_json() == {"type": "ready"}
            socket.send_json({"type": "text", "text": "Test audio."})
            socket.send_json({"type": "end_input"})
            assert len(base64.b64decode(socket.receive_json()["data"])) == 1280
            assert len(base64.b64decode(socket.receive_json()["data"])) == 320
            assert socket.receive_json() == {"type": "done"}
