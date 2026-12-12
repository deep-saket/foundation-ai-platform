"""Backward-compatible import for the canonical vLLM adapter.

New code should import :class:`VLLMModelServer` from
``llm_platform.serving.vllm_client``. This alias remains temporarily for
downstream callers that imported the early prototype module.
"""

from __future__ import annotations

from llm_platform.serving.vllm_client import VLLMModelServer

VllmModelServer = VLLMModelServer

__all__ = ["VLLMModelServer", "VllmModelServer"]
