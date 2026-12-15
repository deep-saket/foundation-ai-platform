"""FastAPI application factory."""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from llm_platform.bootstrap import PlatformApplication, PlatformApplicationBuilder
from llm_platform.gateway.console import mount_console
from llm_platform.gateway.realtime_speech import router as realtime_speech_router
from llm_platform.gateway.routes import router, v1_router
from llm_platform.gateway.speech import router as speech_router
from llm_platform.services.lifecycle_worker import run_lifecycle_loop

logger = logging.getLogger(__name__)


async def _prewarm(platform: PlatformApplication, capabilities: list[str]) -> None:
    try:
        await platform.chat_service.prewarm_capabilities(capabilities)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("Model pre-warm failed")


@asynccontextmanager
async def lifespan(app: FastAPI):
    worker_task = asyncio.create_task(run_lifecycle_loop(app))
    platform = app.state.platform_application
    prewarm_task: asyncio.Task[None] | None = None
    capabilities = platform.config.serving.prewarm_capabilities
    if capabilities:
        prewarm_task = asyncio.create_task(_prewarm(platform, capabilities))

    try:
        yield
    finally:
        tasks = [worker_task]
        if prewarm_task is not None:
            tasks.append(prewarm_task)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def create_app(platform_application: PlatformApplication) -> FastAPI:
    app = FastAPI(title="Foundation AI Platform", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_payload(_request: Request, error: RequestValidationError) -> JSONResponse:
        detail = [
            {key: item[key] for key in ("type", "loc", "msg")}
            if "messages" not in item["loc"]
            else {"type": item["type"], "loc": item["loc"], "msg": "Invalid message or attachment."}
            for item in error.errors()
        ]
        return JSONResponse({"detail": detail}, status_code=422)

    allowed_origins = platform_application.config.gateway.cors_allowed_origins
    if allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=allowed_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type"],
        )

    @app.middleware("http")
    async def authenticate(request: Request, call_next):  # type: ignore[no-untyped-def]
        expected = os.getenv(platform_application.config.gateway.api_key_env)
        public = request.url.path in {
            "/health", "/v1/health", "/ui", "/ui/", "/ui/app.js", "/ui/style.css", "/ui/speech-capture.js",
        }
        if expected and not public:
            supplied = request.headers.get("authorization", "")
            if not hmac.compare_digest(supplied, f"Bearer {expected}"):
                return JSONResponse({"detail": "invalid API key"}, status_code=401)
        return await call_next(request)

    app.state.platform_application = platform_application
    app.state.realtime_sessions = 0
    app.include_router(router)
    app.include_router(v1_router)
    app.include_router(speech_router)
    app.include_router(realtime_speech_router)
    mount_console(app)
    return app



def create_default_app() -> FastAPI:
    """Build the default FastAPI app from 'configs/platform.yaml'."""
    return PlatformApplicationBuilder().create_fastapi_app("configs/platform.yaml")
