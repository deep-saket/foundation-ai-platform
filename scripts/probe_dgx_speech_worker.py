"""Smoke-test private speech inference before enabling registry routing."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import wave
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx
from websockets.asyncio.client import connect
from websockets.typing import Subprotocol

from llm_platform.schemas.realtime_speech import SPEECH_PROTOCOL


async def probe(origin: str, wav: Path, model: str, capability: str, phrase: str) -> None:
    """Require native inference output, not just a health advertisement."""
    async with httpx.AsyncClient(base_url=origin, timeout=40, trust_env=False) as http:
        health = (await http.get("/health")).raise_for_status().json()
        caps = health["models"].get(model)
        if not caps:
            raise RuntimeError(f"{model} is not ready at {origin}.")
        assert capability in (caps if isinstance(caps, list) else [caps])
        if capability in {"transcription", "streaming_asr"} and "transcription" in caps:
            data = base64.b64encode(wav.read_bytes()).decode()
            payload = {"model": model, "audio": {"url": f"data:audio/wav;base64,{data}"}}
            response = await http.post("/internal/speech/transcription", json=payload)
            assert response.is_success, response.text
            assert phrase.casefold() in response.json()["text"].casefold(), response.json()["text"]
            print(model, "clip passed")
            if capability == "transcription":
                return
    parsed = urlsplit(origin)
    url = urlunsplit(("wss" if parsed.scheme == "https" else "ws", parsed.netloc, "/internal/speech/realtime", "", ""))
    async with asyncio.timeout(90), connect(url, proxy=None, subprotocols=[Subprotocol(SPEECH_PROTOCOL)]) as ws:
        await ws.send(json.dumps({"type": "start", "model": model, "capability": capability}))
        assert json.loads(await ws.recv())["type"] == "ready"

        async def send() -> None:
            if capability.endswith("_tts") or capability == "speech_synthesis":
                await ws.send('{"type":"text","text":"Hello from the DGX."}')
            else:
                with wave.open(str(wav), "rb") as clip:
                    assert (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) == (16_000, 1, 2)
                    while data := clip.readframes(640):
                        await ws.send(json.dumps({"type": "audio", "data": base64.b64encode(data).decode()}))
            await ws.send('{"type":"end_input"}')

        sending = asyncio.create_task(send())
        events = []
        try:
            while (event := json.loads(await ws.recv()))["type"] != "done":
                events.append(event)
                assert len(events) <= 4096
            await sending
        finally:
            if not sending.done():
                sending.cancel()
                await asyncio.gather(sending, return_exceptions=True)
        if capability == "streaming_asr":
            assert any(e["final"] and phrase.casefold() in e["text"].casefold() for e in events), events[-4:]
            assert any(not e["final"] and e["text"] for e in events), "No partial transcript"
        elif capability in {"turn_projection", "turn_completion"}:
            assert events and all(e["type"] == "turn" for e in events)
        else:
            pcm = b"".join(base64.b64decode(e["data"]) for e in events)
            assert len(pcm) > 10_000 and any(pcm), "Expected nonempty PCM"
        print(model, capability, "passed", len(events), "events")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("origin")
    parser.add_argument("wav", type=Path)
    parser.add_argument("model")
    parser.add_argument("capability")
    parser.add_argument("--phrase", default="purple elephant")
    args = parser.parse_args()
    asyncio.run(probe(args.origin, args.wav, args.model, args.capability, args.phrase))
