"""NVIDIA PersonaPlex with configured system role and bundled voice."""

from __future__ import annotations

import asyncio
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import FastAPI
from pydantic import Field

from llm_platform.serving.mimi_worker import MimiModel, MimiRuntime, create_app
from llm_platform.utils.config_loader import ConfigLoader


class PersonaPlexConfig(MimiModel):
    """Pin the gated NVIDIA checkpoint and operator-controlled prompts."""

    voice: str = Field(pattern=r"^[A-Z0-9]{1,16}$")
    role: str = Field(min_length=1, max_length=512)

    @classmethod
    def load(cls) -> PersonaPlexConfig:
        return ConfigLoader("FOUNDATION_PERSONAPLEX").load("configs/deployments/speech-personaplex.yaml", cls)


class PersonaPlexRuntime(MimiRuntime):
    """Use NVIDIA's native conditioned generator with the shared PCM transport."""

    def __init__(self, config: PersonaPlexConfig) -> None:
        import sentencepiece
        import torch
        from huggingface_hub import hf_hub_download
        from moshi.models import LMGen, loaders

        self.config = config

        def download(name: str) -> str:
            return hf_hub_download(config.source, name, revision=config.revision, token=True)

        archive = download("voices.tgz")  # Fail on missing authorization before downloading weights.
        device = torch.device(config.device)
        self.mimi = loaders.get_mimi(download(loaders.MIMI_NAME), device)
        self.model = loaders.get_moshi_lm(download(loaders.MOSHI_NAME), device=device).eval()
        self.codec_rate = self.mimi.sample_rate
        self.codec_frame = round(self.codec_rate / self.mimi.frame_rate)
        self.lock = asyncio.Lock()
        self.generator = LMGen(
            self.model, audio_silence_frame_cnt=int(0.5 * self.mimi.frame_rate), device=device,
            frame_rate=self.mimi.frame_rate, sample_rate=self.codec_rate,
        )
        self.mimi.streaming_forever(1)
        self.generator.streaming_forever(1)
        text = sentencepiece.SentencePieceProcessor(model_file=download(loaders.TEXT_TOKENIZER_NAME))
        self.generator.text_prompt_tokens = text.encode(f"<system> {config.role} <system>")
        with TemporaryDirectory(prefix="personaplex-voice-") as directory, tarfile.open(archive, "r:gz") as voices:
            member = next((item for item in voices.getmembers() if item.isfile()
                           and Path(item.name).name == f"{config.voice}.pt"), None)
            if member is None or not 0 < member.size <= 64 * 1024 * 1024:
                raise ValueError("The configured PersonaPlex preset was not in the pinned archive.")
            data = voices.extractfile(member)
            if data is None:
                raise ValueError("The configured PersonaPlex preset could not be opened.")
            path = Path(directory) / "preset.pt"
            with data:
                path.write_bytes(data.read())
            self.generator.load_voice_prompt_embeddings(str(path))
        self.check_audio()

    def prepare_session(self) -> None:
        """Reapply role and voice conditioning before each native conversation."""
        super().prepare_session()
        self.generator.step_system_prompts(self.mimi)
        self.mimi.reset_streaming()


def create_personaplex_app() -> FastAPI:
    """Load only the gated runtime in this dedicated worker process."""
    def load() -> dict[str, MimiRuntime]:
        config = PersonaPlexConfig.load()
        return {config.name: PersonaPlexRuntime(config)}

    return create_app(load)
