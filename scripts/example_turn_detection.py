"""Send one PCM WAV to each Ready turn detector through the gateway."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import wave
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException
from websockets.typing import Subprotocol

MODELS = ("LiveKit Turn Detector v1.1-mini", "Easy Turn")


def read_pcm(wav_path: Path) -> bytes:
    """Read WAV frames without the container header expected only in the file."""
    with wave.open(str(wav_path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
            raise ValueError("Convert the WAV to 16 kHz mono PCM16 first.")
        if not 4000 <= wav.getnframes() <= 28 * 16000:
            raise ValueError("Use a WAV between 0.25 and 28 seconds long.")
        return wav.readframes(wav.getnframes())


async def show_turns(url: str, key: str, deployment_id: str, pcm: bytes) -> None:
    """Print each turn as it arrives, including scores when the model supplies one."""
    async with asyncio.timeout(60), connect(url, subprotocols=[Subprotocol("foundation.speech.v1")], proxy=None) as ws:
        await ws.send(json.dumps({"type": "start", "capability": "turn_completion",
                                  "deployment_id": deployment_id, "api_key": key}))
        ready = json.loads(await ws.recv())
        if ready["type"] != "ready" or ready["deployment_id"] != deployment_id:
            raise RuntimeError("The selected deployment did not acknowledge the session.")

        async def upload() -> None:
            # 640 samples (40 ms) per message. Send while receiving predictions.
            for offset in range(0, len(pcm), 1280):
                data = base64.b64encode(pcm[offset:offset + 1280]).decode("ascii")
                await ws.send(json.dumps({"type": "audio", "data": data}))
            await ws.send(json.dumps({"type": "end_input"}))

        async def receive() -> None:
            count = 0
            while (event := json.loads(await ws.recv()))["type"] != "done":
                if event["type"] == "turn":
                    count += 1
                    score = event.get("confidence")
                    print(event["state"] if score is None else f"{event['state']} (score {score:.2f})")
            if not count:
                raise RuntimeError("The worker finished without a turn label. Try a clear spoken utterance.")

        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(upload())
            tasks.create_task(receive())


async def run(base: str, key: str, pcm: bytes) -> int:
    """Resolve each named deployment explicitly so it cannot route to another model."""
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    async with httpx.AsyncClient(base_url=base, headers=headers, trust_env=False) as http:
        fleet = (await http.get("/v1/console/overview")).raise_for_status().json()
    parts = urlsplit(base)
    url = urlunsplit(("wss" if parts.scheme == "https" else "ws", parts.netloc, "/v1/audio/realtime", "", ""))
    failed = False
    for name in MODELS:
        print(f"\n{name}", flush=True)
        ids = {model["id"] for model in fleet["models"] if model["name"] == name
               and "turn_completion" in model["capabilities"]}
        target = next((entry for entry in fleet["deployments"] if entry["model_id"] in ids
                       and entry["status"] == "ready" and entry["lifecycle"] != "FAILED"), None)
        if target is None:
            print("No Ready turn-completion deployment.")
            failed = True
            continue
        try:
            await show_turns(url, key, target["deployment_id"], pcm)
        except (WebSocketException, OSError, RuntimeError) as error:
            print(f"Turn detection failed: {error}")
            failed = True
        except ExceptionGroup as errors:
            for error in errors.exceptions:
                print(f"Turn detection failed: {error}")
            failed = True
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--base", default="http://127.0.0.1:18000")
    parser.add_argument("--key-stdin", action="store_true", help="Read the gateway key from stdin instead of env.")
    args = parser.parse_args()
    key = input().strip() if args.key_stdin else os.getenv("LLM_PLATFORM_API_KEY", "")
    try:
        raise SystemExit(asyncio.run(run(args.base, key, read_pcm(args.wav))))
    except (ValueError, OSError, wave.Error, httpx.HTTPError) as error:
        parser.exit(1, f"{error}\n")
