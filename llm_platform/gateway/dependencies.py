"""Gateway dependency helpers."""

from __future__ import annotations

from fastapi import Depends, Request

from llm_platform.bootstrap import PlatformApplication
from llm_platform.services.chat import ChatService


def get_application(request: Request) -> PlatformApplication:
    """Return the process-wide application container from FastAPI state."""
    return request.app.state.platform_application


async def get_chat_service(
    app_state: PlatformApplication = Depends(get_application),
) -> ChatService:
    """Return the chat service from the shared application container."""
    return app_state.chat_service
