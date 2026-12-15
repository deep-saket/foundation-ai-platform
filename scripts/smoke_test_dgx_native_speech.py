"""Verify named native speech deployments with non-private fixtures."""

from __future__ import annotations

import argparse
import asyncio
import base64
import os
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx

from scripts.smoke_test_dgx_speech_cpu import audio_data, fixture, session


async def verify(base: str, key: str, model: str, wav_path: Path, phrase: str) -> None:
    """Check every relevant speech profile advertised by one active model."""
    parsed = urlsplit(base)
    url = urlunsplit(("wss" if parsed.scheme == "https" else "ws", parsed.netloc, "/v1/audio/realtime", "", ""))
    wav, pcm, _ = fixture(wav_path)
    chunks = [{"type": "audio", "data": base64.b64encode(pcm[i:i + 1280]).decode()}
              for i in range(0, len(pcm), 1280)]
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    async with httpx.AsyncClient(base_url=base, headers=headers, timeout=30, trust_env=False) as http:
        inventory = (await http.get("/v1/console/overview")).raise_for_status().json()
        targets = {row["id"]: row for row in inventory["models"] if row["name"] == model}
        record = next((row for row in inventory["deployments"]
                       if row["model_id"] in targets and row["status"] == "ready" and row["lifecycle"] != "FAILED"), None)
        if record is None:
            raise RuntimeError(f"No Ready deployment for {model}.")
        target = targets[record["model_id"]]
        deployment = record["deployment_id"]
        for capability in target["capabilities"]:
            if capability == "transcription":
                response = (await http.post("/v1/audio/transcriptions", json={
                    "audio": audio_data(wav), "deployment_id": deployment,
                })).raise_for_status().json()
                assert phrase.casefold() in response["result"]["text"].casefold(), model
            elif capability == "streaming_asr":
                events = await session(url, key, capability, deployment, chunks)
                final = " ".join(event["text"] for event in events if event["final"])
                assert phrase.casefold() in final.casefold(), final
                assert any(not event["final"] and event["text"] for event in events), "No partial transcript."
            elif capability in {"turn_projection", "turn_completion"}:
                events = await session(url, key, capability, deployment, chunks)
                assert events and all(event["type"] == "turn" for event in events), model
            elif capability in {"streaming_tts", "low_latency_tts", "full_duplex_speech", "speech_synthesis", "spoken_reply"}:
                inputs = chunks if capability in {"full_duplex_speech", "spoken_reply"} else [
                    {"type": "text", "text": "Hello from the DGX."},
                ]
                events = await session(url, key, capability, deployment, inputs)
                pcm_output = b"".join(base64.b64decode(event["data"]) for event in events
                                      if event["type"] == "audio_output")
                assert len(pcm_output) > 16000 and any(pcm_output), model
            else:
                continue
            print(f"{model}: {capability} passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("wav", type=Path)
    parser.add_argument("--phrase", default="purple elephant")
    parser.add_argument("--base", default="http://127.0.0.1:18000")
    parser.add_argument("--key-stdin", action="store_true")
    args = parser.parse_args()
    key = input().strip() if args.key_stdin else os.getenv("LLM_PLATFORM_API_KEY", "")
    asyncio.run(verify(args.base, key, args.model, args.wav, args.phrase))
