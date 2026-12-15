"""Validate native ASR audio and event mappings without model runtimes."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from llm_platform.serving.asr_bridge import ASRCatalog, NativeASRSession


@pytest.mark.parametrize(("model_id", "native_packets", "expected_native"), [
    ("nemotron-streaming-en", [
        {"type": "conversation.item.input_audio_transcription.delta", "delta": "Hello"},
        {"type": "conversation.item.input_audio_transcription.completed", "transcript": "Hello world"},
        {"type": "input_audio_buffer.committed"},
    ], [
        {"type": "session.update", "session": {"sample_rate": 16000, "language": "en"}},
        b"\0\0",
        {"type": "input_audio_buffer.commit"},
    ]),
    ("voxtral-realtime", [
        {"type": "transcription.delta", "delta": "Hello"},
        {"type": "transcription.done", "text": "Hello world"},
    ], [
        {"type": "session.update", "model": "mistralai/Voxtral-Mini-4B-Realtime-2602"},
        {"type": "input_audio_buffer.commit"},
        {"type": "input_audio_buffer.append", "audio": "AAA="},
        {"type": "input_audio_buffer.commit", "final": True},
    ]),
])
def test_native_realtime_asr_mapping(model_id, native_packets, expected_native):
    async def verify():
        config = ASRCatalog.load()
        config.model_ids = [model_id]
        binding = next(iter(config.selected().values()))
        native, client = AsyncMock(), AsyncMock()
        native.recv.side_effect = [json.dumps(item) for item in [{"type": "session.created"}, *native_packets]]
        client.receive_text.side_effect = ['{"type":"audio","data":"AAA="}', '{"type":"end_input"}']
        session = NativeASRSession(binding, native, client)
        await session.initialize()
        with pytest.raises(StopAsyncIteration):
            await session.upload()
        await session.download()
        sent = [call.args[0] for call in native.send.call_args_list]
        assert [json.loads(item) if isinstance(item, str) else item for item in sent] == expected_native
        assert [json.loads(call.args[0]) for call in client.send_text.call_args_list] == [
            {"type": "transcript", "text": "Hello", "final": False},
            {"type": "transcript", "text": "Hello world", "final": True},
        ]
        assert [call.args[0] for call in client.send_json.call_args_list] == [{"type": "ready"}, {"type": "done"}]

    asyncio.run(verify())
