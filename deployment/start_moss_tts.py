"""Resolve pinned MOSS checkpoints before starting its private native API."""

import os
import sys

from huggingface_hub import snapshot_download


def main() -> None:
    """Resolve both snapshots locally, then replace the bootstrap process."""
    model = snapshot_download(os.environ["DGX_MOSS_MODEL"], revision=os.environ["DGX_MOSS_REVISION"])
    codec = snapshot_download(os.environ["DGX_MOSS_CODEC"], revision=os.environ["DGX_MOSS_CODEC_REVISION"],
                              allow_patterns=["*.safetensors", "*.json", "*.py"])
    os.execv(sys.executable, [sys.executable, "fast_api.py", "--port", "8080", "--target_sr", "16000",
                              "--model_path", model, "--tokenizer_path", model, "--codec_model_path", codec])


if __name__ == "__main__":
    main()
