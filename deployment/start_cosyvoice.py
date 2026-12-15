"""Seed the verified tokenizer cache before launching CosyVoice on vLLM-Omni."""

import hashlib
import os
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download


def main() -> None:
    """Use the pinned checkpoint snapshot rather than a runtime ModelScope download."""
    model = os.environ["DGX_COSYVOICE_MODEL"]
    revision = os.environ["DGX_COSYVOICE_REVISION"]
    tokenizer = Path(hf_hub_download(model, "speech_tokenizer_v3.onnx", revision=revision)).resolve()
    with tokenizer.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != os.environ["DGX_COSYVOICE_TOKENIZER_SHA256"]:
            raise ValueError("CosyVoice tokenizer checksum does not match the pinned artifact.")
    directory = Path(os.environ["XDG_CACHE_HOME"]) / "s3tokenizer"
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / f".tokenizer-{os.getpid()}.onnx"
    temporary.symlink_to(tokenizer)
    temporary.replace(directory / "speech_tokenizer_v3_25hz.onnx")
    os.execvp("vllm", ["vllm", "serve", model, "--revision", revision, *sys.argv[1:]])


if __name__ == "__main__":
    main()
