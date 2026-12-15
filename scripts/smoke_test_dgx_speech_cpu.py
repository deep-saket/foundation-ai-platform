"""Verify native CPU candidates through the DGX gateway, not worker health alone."""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import wave
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx
from websockets.asyncio.client import connect
from websockets.typing import Subprotocol

from llm_platform.schemas.realtime_speech import SPEECH_PROTOCOL
from llm_platform.serving.speech_cpu import CPUCatalog


def fixture(path: Path) -> tuple[bytes, bytes, bytes]:
    """Load a 16 kHz mono PCM fixture and construct a one-second silence clip."""
    with wave.open(str(path)) as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (16_000, 1, 2):
            raise ValueError("Use a 16 kHz, mono, PCM16 WAV clip of someone speaking.")
        pcm = source.readframes(source.getnframes())
    silent = io.BytesIO()
    with wave.open(silent, "wb") as result:
        result.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        result.writeframes(bytes(32_000))
    return path.read_bytes(), pcm, silent.getvalue()


def audio_data(data: bytes) -> dict[str, str]:
    return {"url": f"data:audio/wav;base64,{base64.b64encode(data).decode()}"}


async def session(url: str, key: str, capability: str, deployment: str, packets: list[dict]) -> list[dict]:
    """Send a bounded input fixture and require final completion."""
    async with asyncio.timeout(45), connect(url, subprotocols=[Subprotocol(SPEECH_PROTOCOL)], proxy=None) as ws:
        await ws.send(json.dumps({
            "type": "start", "api_key": key, "capability": capability, "deployment_id": deployment,
        }))
        ready = json.loads(await ws.recv())
        assert ready["type"] == "ready" and ready["deployment_id"] == deployment

        async def send() -> None:
            for packet in packets:
                await ws.send(json.dumps(packet))
            await ws.send('{"type":"end_input"}')

        upload = asyncio.create_task(send())
        try:
            events = []
            while (event := json.loads(await ws.recv()))["type"] != "done":
                events.append(event)
                assert len(events) < 1500, "Worker did not finish its fixture."
            await upload
            return events
        finally:
            if not upload.done():
                upload.cancel()
                await asyncio.gather(upload, return_exceptions=True)


async def verify(base: str, key: str, input_wav: Path) -> None:
    wav, pcm, silent = fixture(input_wav)
    parts = urlsplit(base)
    ws_url = urlunsplit(("wss" if parts.scheme == "https" else "ws", parts.netloc, "/v1/audio/realtime", "", ""))
    frames = [{"type": "audio", "data": base64.b64encode(pcm[i:i + 1280]).decode()} for i in range(0, len(pcm), 1280)]
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    async with httpx.AsyncClient(base_url=base, headers=headers, timeout=15, trust_env=False) as client:
        overview = (await client.get("/v1/console/overview")).raise_for_status().json()
        models = {entry["id"]: entry["name"] for entry in overview["models"]}
        ready = {models[item["model_id"]]: item["deployment_id"] for item in overview["deployments"]
                 if item["status"] == "ready" and item["lifecycle"] != "FAILED"}
        for entry in CPUCatalog.load().models:
            deployment = ready[entry.name]
            if "voice_activity_detection" in entry.capabilities:
                for data, expected in ((wav, True), (silent, False)):
                    result = (await client.post("/v1/audio/vad", json={
                        "audio": audio_data(data), "deployment_id": deployment,
                    })).raise_for_status().json()["result"]
                    assert bool(result["segments"]) is expected, entry.name
                events = await session(ws_url, key, "streaming_vad", deployment, frames)
                assert {"started", "ended"} <= {item["state"] for item in events}, entry.name
                print(f"{entry.name}: speech and silence clips; streaming start and end events")
            elif "turn_completion" in entry.capabilities:
                events = await session(ws_url, key, "turn_completion", deployment, frames)
                assert events and all(item["state"] in {"continue", "complete"} for item in events), entry.name
                print(f"{entry.name}: {len(events)} scored acoustic turn events")
            else:
                for capability in ("streaming_tts", "low_latency_tts"):
                    events = await session(ws_url, key, capability, deployment, [
                        {"type": "text", "text": "This is a speech test."},
                    ])
                    output = b"".join(base64.b64decode(item["data"]) for item in events)
                    assert len(output) > 16_000 and any(output), entry.name
                    print(f"{entry.name}: {capability} produced {len(output) / 32_000:.2f} seconds of audio")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--base", default="http://127.0.0.1:18000")
    parser.add_argument("--key-stdin", action="store_true", help="Read the API key from standard input instead of env.")
    args = parser.parse_args()
    key = input().strip() if args.key_stdin else os.getenv("LLM_PLATFORM_API_KEY", "")
    asyncio.run(verify(args.base, key, args.wav))
