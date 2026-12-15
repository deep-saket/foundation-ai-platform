"""Verify bounded turn handling and PCM output without importing Torch."""

import base64
from threading import Event
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from llm_platform.schemas.enums import Capability
from llm_platform.schemas.realtime_speech import SPEECH_PROTOCOL
from llm_platform.serving.liquid_audio_worker import (
    LiquidAudioConfig,
    TurnInput,
    create_app,
)


def test_reply_buffer_does_not_truncate() -> None:
    turn = TurnInput(Capability.SPOKEN_REPLY, 8000)
    chunk = base64.b64encode(bytes(8000)).decode()
    assert turn.push(f'{{"type":"audio","data":"{chunk}"}}') is None
    with pytest.raises(ValueError, match="duration"):
        turn.push('{"type":"audio","data":"AAA="}')
    assert turn.push('{"type":"end_input"}') == bytes(8000)


def test_text_session_waits_for_end_input_and_returns_pcm() -> None:
    received = []

    def generate(capability: Capability, text: str, cancelled: Event) -> bytes:
        assert not cancelled.is_set()
        received.append((capability, text))
        return b"\xff\x00" * 2

    app = create_app(lambda: SimpleNamespace(config=LiquidAudioConfig.load(), generate=generate))
    with TestClient(app) as client:
        name = LiquidAudioConfig.load().name
        health = client.get("/health").json()
        assert set(health["models"][name]) == {"transcription", "speech_synthesis", "spoken_reply"}
        with client.websocket_connect("/internal/speech/realtime", subprotocols=[SPEECH_PROTOCOL]) as socket:
            socket.send_json({"type": "start", "model": name, "capability": "speech_synthesis"})
            assert socket.receive_json() == {"type": "ready"}
            socket.send_json({"type": "text", "text": "Hello"})
            assert not received
            socket.send_json({"type": "end_input"})
            assert socket.receive_json() == {"type": "audio_output", "data": "/wD/AA=="}
            assert socket.receive_json() == {"type": "done"}
            assert received == [(Capability.SPEECH_SYNTHESIS, "Hello")]
