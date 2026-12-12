"""Same-origin operator console and its authenticated API."""

from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from llm_platform.bootstrap import PlatformApplication
from llm_platform.gateway.dependencies import get_application
from llm_platform.gateway.routes import _translate_error
from llm_platform.schemas.gateway import ChatCompletionRequest
from llm_platform.schemas.modalities import deployment_modalities
from llm_platform.utils.errors import BackendError, PlatformError

router = APIRouter(prefix="/v1/console")
Application = Annotated[PlatformApplication, Depends(get_application)]


class ConsoleRun(BaseModel):
    """Select exact deployments for a sandbox conversation or escalation run."""

    primary_id: str
    secondary_id: str | None = None
    mode: Literal["single", "compare", "on_error"] = "single"
    request: ChatCompletionRequest


@router.get("/overview")
def overview(app: Application, limit: Annotated[int, Query(ge=1, le=200)] = 100) -> dict:
    """Return inventory, live request counts, and recent content-free telemetry."""
    deployments = []
    for deployment in app.registry.list_deployments():
        lifecycle = app.registry.get_lifecycle(deployment.deployment_id)
        deployments.append({
            **deployment.model_dump(mode="json", exclude={"metadata"}),
            "lifecycle": lifecycle.state if lifecycle else None,
            "in_flight": app.chat_service.active_requests(deployment.deployment_id),
            "placement": deployment.metadata.get("placement"),
            "modalities": deployment_modalities(deployment.metadata).model_dump(mode="json"),
        })
    events = app.telemetry_provider.recent_events(limit)
    return {
        "models": [model.model_dump(mode="json", exclude={"metadata"}) for model in app.registry.list_models()],
        "deployments": deployments,
        "events": [{
            **event.model_dump(mode="json", exclude={"metadata"}),
            **{key: event.metadata.get(key) for key in (
                "capability", "reason", "cold_start", "escalated_from", "input_modalities"
            )},
        } for event in reversed(events)],
    }


@router.post("/runs")
async def run_console(payload: ConsoleRun, app: Application) -> dict:
    """Run a selected deployment and optionally compare or retry on another."""
    if payload.mode != "single" and (not payload.secondary_id or payload.secondary_id == payload.primary_id):
        raise HTTPException(422, "Choose two distinct ready deployments.")
    if payload.request.metadata:
        raise HTTPException(422, "Console requests accept chat messages and generation settings only.")
    try:
        app.chat_service.validate_chat_target(payload.primary_id, payload.request)
        if payload.mode != "single" and payload.secondary_id:
            app.chat_service.validate_chat_target(payload.secondary_id, payload.request)
    except PlatformError as error:
        raise _translate_error(error) from error

    async def attempt(deployment_id: str, escalated_from: str | None = None) -> dict:
        request = payload.request.model_copy(update={"request_id": str(uuid4()), "model": None})
        start = perf_counter()
        result = None
        failure = None
        try:
            result = await app.chat_service.chat_on_deployment(deployment_id, request, escalated_from=escalated_from)
        except BackendError:
            failure = "The serving backend was unavailable."
        except PlatformError as error:
            raise _translate_error(error) from error
        return {
            "deployment_id": deployment_id,
            "request_id": request.request_id,
            "latency_ms": round((perf_counter() - start) * 1000),
            "message": result.message if result else None,
            "error": failure,
        }

    first = await attempt(payload.primary_id)
    attempts = [first]
    if payload.secondary_id and (payload.mode == "compare" or (payload.mode == "on_error" and first["error"])):
        attempts.append(await attempt(payload.secondary_id, payload.primary_id if payload.mode == "on_error" else None))
    return {"attempts": attempts, "escalated": payload.mode == "on_error" and len(attempts) == 2}


def mount_console(app: FastAPI) -> None:
    """Serve the console shell with offline assets from the source checkout."""
    app.include_router(router)
    assets = Path(__file__).resolve().parents[2] / "web_ui"
    if assets.is_dir():
        app.mount("/ui", StaticFiles(directory=assets, html=True), name="console")
