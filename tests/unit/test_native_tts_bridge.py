"""Native PCM boundary and MOSS session tests without model dependencies."""

from threading import Event

import httpx
import pytest

from llm_platform.serving.native_tts_bridge import NativeTTSConfig, NativeTTSRuntime


def test_pcm_alignment_across_transport_chunks() -> None:
    chunks = iter([b"\x01", b"\x02\x03", b"\x04"])
    assert list(NativeTTSRuntime._pcm(chunks, Event())) == [b"\x01\x02", b"\x03\x04"]
    with pytest.raises(ValueError, match="mid-sample"):
        list(NativeTTSRuntime._pcm(iter([b"\x01"]), Event()))


@pytest.mark.parametrize("rate", ["16000", "24000"])
def test_moss_releases_session_on_success_and_invalid_format(rate: str) -> None:
    config = NativeTTSConfig.model_validate({"name": "fixture", "source": "local", "revision": "pinned",
                                           "origin": "http://moss:8080", "protocol": "moss"})
    runtime = NativeTTSRuntime(config)
    paths = []

    def handle(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.method == "GET":
            return httpx.Response(200, content=b"\x01\x02", headers={
                "X-Audio-Codec": "pcm_s16le", "X-Audio-Sample-Rate": rate, "X-Audio-Channels": "1",
            })
        return httpx.Response(200)

    with httpx.Client(base_url="http://moss:8080", transport=httpx.MockTransport(handle)) as client:
        if rate == "16000":
            assert list(runtime._moss(client, "test", Event())) == [b"\x01\x02"]
        else:
            with pytest.raises(ValueError, match="PCM format"):
                list(runtime._moss(client, "test", Event()))
    assert paths[:2] == ["/tts/session/start", "/tts/session/push"]
    assert paths[2].endswith("/audio")
    assert paths[3:] == ["/tts/session/close"]
