"""Verify bounded turn handling and PCM output without importing Torch."""

import base64
from collections.abc import Iterator
from threading import Event
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from llm_platform.schemas.enums import Capability
from llm_platform.schemas.realtime_speech import SPEECH_PROTOCOL
from llm_platform.serving.liquid_audio_worker import (
    FIRST_DECODE_FRAMES,
    LiquidAudioConfig,
    PCM_BYTES_PER_CODEC_FRAME,
    TurnInput,
    _progressive_pcm,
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

    def generate(capability: Capability, text: str, cancelled: Event) -> Iterator[bytes]:
        assert not cancelled.is_set()
        received.append((capability, text))
        yield b"\xff\x00" * 2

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

def test_progressive_pcm_holds_unstable_tail_and_preserves_sample_count() -> None:
    frame_bytes = PCM_BYTES_PER_CODEC_FRAME
    consumed = []

    def frames() -> Iterator[int]:
        for i in range(18):
            consumed.append(i)
            yield i

    def decode(prefix: list[int]) -> bytes:
        # Only the most recent frame has not yet received future context.
        return b"".join(bytes([i]) * frame_bytes for i in prefix[:-1]) + bytes([99]) * frame_bytes

    chunks = _progressive_pcm(frames(), decode, Event())
    first = next(chunks)
    assert len(consumed) == FIRST_DECODE_FRAMES
    assert len(first) == (FIRST_DECODE_FRAMES - 1) * frame_bytes
    assert first + b"".join(chunks) == decode(list(range(18)))


def test_reply_outputs_audio_before_generation_finishes_and_cancels_stale_audio() -> None:
    cancelled_generation = Event()

    def generate(capability: Capability, wav: bytes, cancelled: Event) -> Iterator[bytes]:
        assert capability == Capability.SPOKEN_REPLY
        assert wav == bytes(8000)
        yield b"\xff\x00" * 2
        if not cancelled.wait(timeout=3):
            return
        cancelled_generation.set()
        yield b"\x01\x00" * 2  # Late audio must not reach this interrupted session.

    def runtime() -> SimpleNamespace:
        return SimpleNamespace(config=LiquidAudioConfig.load(), generate=generate)

    with TestClient(create_app(runtime)) as client:
        with client.websocket_connect("/internal/speech/realtime", subprotocols=[SPEECH_PROTOCOL]) as socket:
            socket.send_json({"type": "start", "model": runtime().config.name, "capability": "spoken_reply"})
            assert socket.receive_json() == {"type": "ready"}
            socket.send_json({"type": "audio", "data": base64.b64encode(bytes(8000)).decode()})
            socket.send_json({"type": "end_input"})
            assert socket.receive_json() == {"type": "audio_output", "data": "/wD/AA=="}
            socket.send_json({"type": "interrupt"})
            assert socket.receive()["type"] == "websocket.close"
            assert cancelled_generation.wait(timeout=1)


def test_worker_only_declares_exact_public_presets():
    config = LiquidAudioConfig.load().model_copy(update={
        "reply_prompt": "operator-configured secret text", "max_tokens": 164,
    })
    with TestClient(create_app(lambda: SimpleNamespace(config=config))) as client:
        path = "/internal/speech/runtime-metadata"
        result = client.get(path, params={"model": config.name})
        assert result.status_code == 200
        data = result.json()
        assert set(data["public_presets"]) == {"transcription", "speech_synthesis"}
        assert data["operations"]["spoken_reply"]["audio_top_k"] == 4
        assert data["operations"]["speech_synthesis"]["audio_top_k"] == 64
        assert data["operations"]["transcription"]["max_new_tokens"] == 164
        assert "operator-configured" not in result.text
        assert client.get(path, params={"model": "other"}).status_code == 404


def test_spoken_reply_input_supports_audio_text_and_exact_session_prompt():
    from llm_platform.serving.liquid_audio_worker import SpokenReplyInput

    pcm = bytes(8000)
    chunk = base64.b64encode(pcm).decode()
    turn = TurnInput(Capability.SPOKEN_REPLY, len(pcm), " My prompt. ")
    assert turn.push(f'{{"type":"audio","data":"{chunk}"}}') is None
    assert turn.push('{"type":"text","text":"Typed question"}') is None
    assert turn.push('{"type":"end_input"}') == SpokenReplyInput(pcm, "Typed question", " My prompt. ")
    text_only = TurnInput(Capability.SPOKEN_REPLY, len(pcm))
    text_only.push('{"type":"text","text":"Typed question"}')
    assert text_only.push('{"type":"end_input"}') == SpokenReplyInput(b"", "Typed question", None)
