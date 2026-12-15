"""Easy Turn's native WeNet acoustic and linguistic turn classifier."""

from __future__ import annotations

import asyncio
import base64
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from llm_platform.schemas.enums import Capability
from llm_platform.schemas.realtime_speech import (
    INPUT_EVENTS,
    PCM_RATE,
    SPEECH_PROTOCOL,
    TurnEvent,
    WorkerStart,
)
from llm_platform.schemas.speech import SpeechWorkerHealth
from llm_platform.utils.config_loader import ConfigLoader


class EasyTurnConfig(BaseModel):
    """Pin the acoustic checkpoint, tokenizer, and corresponding WeNet recipe."""

    name: str
    source: str
    revision: str
    tokenizer_source: str
    tokenizer_revision: str
    recipe: Path

    @classmethod
    def load(cls) -> EasyTurnConfig:
        return ConfigLoader("FOUNDATION_EASY_TURN").load("configs/deployments/speech-easy-turn.yaml", cls)


def parse_turn(output: str) -> TurnEvent:
    """Translate the terminal label without forwarding a private transcript."""
    labels: dict[str, Literal["continue", "complete", "backchannel", "wait"]] = {
        "<incomplete>": "continue", "<complete>": "complete", "<backchannel>": "backchannel", "<wait>": "wait",
    }
    match = re.search(r"<(incomplete|complete|backchannel|wait)>\s*(?:<\|endoftext\|>\s*)?$", output, re.IGNORECASE)
    if match is None:
        raise ValueError("Easy Turn did not emit a supported terminal label.")
    return TurnEvent(type="turn", state=labels[f"<{match[1].lower()}>"])


class EasyTurnRuntime:
    """Run the published feature extraction and decoder on a bounded audio window."""

    def __init__(self, config: EasyTurnConfig) -> None:
        import torch
        import yaml
        from huggingface_hub import hf_hub_download, snapshot_download
        from wenet.llm_asr.llmasr_model import LLMASR_Model
        from wenet.transformer.encoder import TransformerEncoder

        self.config = config
        checkpoint = hf_hub_download(config.source, "checkpoint.pt", revision=config.revision)
        tokenizer = snapshot_download(config.tokenizer_source, revision=config.tokenizer_revision)
        recipe = yaml.safe_load((config.recipe / "train.yaml").read_text())
        prompts = yaml.safe_load((config.recipe / "prompt.yaml").read_text())
        self.prompt = prompts["<TRANSCRIBE> <BACKCHANNEL> <COMPLETE>"][0].lstrip("\u200b")
        encoder = TransformerEncoder(recipe["input_dim"], global_cmvn=None, **recipe["encoder_conf"])
        self.model = LLMASR_Model(
            encoder=encoder, encoder_output_dim=recipe["encoder_conf"]["output_size"],
            llm_path=tokenizer, lora=recipe["use_lora"], is_inference=True,
            downsample_rate=recipe["downsample_rate"], adapter_type=recipe["adapter_type"],
            speech_token_num=recipe["speech_token_num"], train_speech_out=True,
        )
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval().to("cuda")

    def detect(self, pcm: bytes) -> TurnEvent:
        """Decode one user audio turn; only the resulting label leaves the worker."""
        import numpy as np
        import torch
        from whisper.audio import log_mel_spectrogram

        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        with torch.inference_mode():
            mel = log_mel_spectrogram(samples, n_mels=80).T.unsqueeze(0).to("cuda")
            length = torch.tensor([mel.shape[1]], device="cuda")
            result = self.model.generate(wavs=mel, wavs_len=length, prompt=self.prompt)
        return parse_turn(result[0])


def create_app() -> FastAPI:
    """Expose final turn labels using the existing private worker transport."""
    runtime: EasyTurnRuntime
    active = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        nonlocal runtime
        runtime = EasyTurnRuntime(EasyTurnConfig.load())
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    def health() -> SpeechWorkerHealth:
        return SpeechWorkerHealth(status="ready", realtime_protocol="foundation.speech.v1",
                                  models={runtime.config.name: [Capability.TURN_COMPLETION]})

    @app.websocket("/internal/speech/realtime")
    async def realtime(socket: WebSocket) -> None:
        if SPEECH_PROTOCOL not in socket.scope.get("subprotocols", []):
            await socket.close(code=1008)
            return
        await socket.accept(subprotocol=SPEECH_PROTOCOL)
        try:
            start = WorkerStart.model_validate_json(await asyncio.wait_for(socket.receive_text(), 5))
            if start.model != runtime.config.name or start.capability != Capability.TURN_COMPLETION:
                await socket.close(code=1008)
                return
            if active.locked():
                await socket.close(code=1013)
                return
            async with active:
                audio = bytearray()
                await socket.send_json({"type": "ready"})
                while True:
                    event = INPUT_EVENTS.validate_json(await socket.receive_text())
                    if event.type == "interrupt":
                        audio.clear()
                    elif event.type == "audio" and event.track != "assistant":
                        audio.extend(base64.b64decode(event.data))
                        del audio[:max(0, len(audio) - 2 * PCM_RATE * 28)]
                    elif event.type == "end_input":
                        if len(audio) >= PCM_RATE // 2:
                            result = await run_in_threadpool(runtime.detect, bytes(audio))
                            await socket.send_text(result.model_dump_json(exclude_none=True))
                        await socket.send_json({"type": "done"})
                        break
            await socket.close()
        except WebSocketDisconnect:
            return
        except (ValueError, TimeoutError):
            await socket.close(code=1008)

    return app
