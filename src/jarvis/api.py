"""HTTP API. Interactive documentation is served at /docs."""

from __future__ import annotations

import hmac
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from jarvis import __version__
from jarvis.schemas import Approval, ApprovalStatus, Memory, RunRecord, TraceEvent
from jarvis.service import Jarvis
from jarvis.settings import Settings
from jarvis.store import Conflict, NotFound
from jarvis.whatsapp import WhatsAppChannel, WhatsAppConfig


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str
    session_id: str = Field(min_length=1, max_length=80)
    message: str = Field(min_length=1, max_length=8000)


class DecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["approve", "reject"]
    reviewer: str = Field(min_length=1, max_length=80)
    note: str = Field(default="", max_length=500)


def create_app(
    settings: Settings | None = None,
    jarvis: Jarvis | None = None,
    whatsapp: WhatsAppChannel | None = None,
) -> FastAPI:
    settings = settings or (jarvis.settings if jarvis else Settings.from_env())
    service = jarvis or Jarvis(settings)
    config = WhatsAppConfig.from_env()
    channel = whatsapp or (WhatsAppChannel(service, config) if config else None)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        service.close()

    app = FastAPI(
        title="Jarvis",
        version=__version__,
        description="A chat assistant with memory, tools and human approval.",
        lifespan=lifespan,
    )

    def authorised(authorization: Annotated[str | None, Header()] = None) -> None:
        """One key for the whole deployment. ``user_id`` is trusted once the key is accepted."""
        if settings.api_key is None:
            return
        if not hmac.compare_digest(
            (authorization or "").encode(), f"Bearer {settings.api_key}".encode()
        ):
            raise HTTPException(401, "missing or wrong API key")

    @app.exception_handler(NotFound)
    async def not_found(_: Request, exc: NotFound) -> JSONResponse:
        return JSONResponse({"detail": f"{exc.args[0]} not found"}, 404)

    @app.exception_handler(Conflict)
    async def conflict(_: Request, exc: Conflict) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, 409)

    guarded = [Depends(authorised)]

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok", "provider": service.provider.name, "version": __version__}

    @app.post("/v1/chat", dependencies=guarded, tags=["chat"])
    def chat(body: ChatRequest) -> RunRecord:
        """Send one message. Status ``awaiting_approval`` means that nothing was done yet."""
        return service.chat(body.user_id, body.session_id, body.message)

    @app.get("/v1/approvals", dependencies=guarded, tags=["approvals"])
    def approvals(status: ApprovalStatus | None = ApprovalStatus.PENDING) -> list[Approval]:
        return service.store.approvals(status)

    @app.post("/v1/approvals/{approval_id}", dependencies=guarded, tags=["approvals"])
    def decide(approval_id: str, body: DecisionRequest) -> RunRecord:
        """Decide once. The paused run continues and its new state is returned."""
        return service.decide(approval_id, body.decision == "approve", body.reviewer, body.note)

    @app.get("/v1/users/{user_id}/memories", dependencies=guarded, tags=["memory"])
    def memories(user_id: str, include_superseded: bool = False) -> list[Memory]:
        service.user(user_id)
        store = service.memory
        return store.history(user_id) if include_superseded else store.active(user_id)

    @app.delete("/v1/users/{user_id}/memories", dependencies=guarded, tags=["memory"])
    def forget(user_id: str, subject: str) -> dict[str, int]:
        service.user(user_id)
        return {"forgotten": len(service.memory.forget(user_id, subject))}

    @app.get("/v1/runs/{run_id}", dependencies=guarded, tags=["traces"])
    def run(run_id: str) -> RunRecord:
        return service.store.get_run(run_id)

    @app.get("/v1/runs/{run_id}/trace", dependencies=guarded, tags=["traces"])
    def trace(run_id: str) -> list[TraceEvent]:
        return service.store.events(run_id)

    @app.get("/v1/runs/{run_id}/trace.jsonl", dependencies=guarded, tags=["traces"])
    def trace_jsonl(run_id: str) -> Response:
        lines = "".join(f"{e.model_dump_json()}\n" for e in service.store.events(run_id))
        return Response(lines, media_type="application/x-ndjson")

    if channel is not None:
        wa = channel

        @app.get("/channels/whatsapp", tags=["whatsapp"])
        def verify(request: Request) -> PlainTextResponse:
            q = request.query_params
            token = q.get("hub.verify_token", "")
            if q.get("hub.mode") == "subscribe" and hmac.compare_digest(
                token.encode(), wa.config.verify_token.encode()
            ):
                return PlainTextResponse(q.get("hub.challenge", ""))
            raise HTTPException(403, "verification failed")

        @app.post("/channels/whatsapp", tags=["whatsapp"])
        async def receive(request: Request, background: BackgroundTasks) -> dict[str, str]:
            body = await request.body()
            if not wa.valid_signature(body, request.headers.get("x-hub-signature-256")):
                raise HTTPException(401, "bad signature")
            # Meta expects a quick 200, so the agent runs after the response.
            background.add_task(wa.handle, json.loads(body))
            return {"status": "accepted"}

    return app
