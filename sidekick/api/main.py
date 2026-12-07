"""HTTP API.

    POST /chat     {thread_id, message}                       -> TurnResult
    POST /devices  {public_key}                               -> {device_id}
    POST /confirm  {thread_id, draft_id, approve, acknowledge_risk, device_id, signature}
                                                              -> TurnResult
    GET  /health   readiness and configuration summary
    GET  /users    demo users (for the UI's user switcher)

Authentication is simulated with an `X-User-Id` header (demo users u001-u003). In a real service
the user id would come from a verified session; it is never taken from the model.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request, Response
from pydantic import BaseModel, Field

from sidekick.config import get_settings
from sidekick.graph.runtime import AgentRuntime, ConfirmationError, build_runtime
from sidekick.llm.prompts import PromptRegistry
from sidekick.obs import log_event, setup_logging, trace_id_var
from sidekick.retrieval.ingest import ingest
from sidekick.wallet.seed import USERS
from sidekick.wallet.service import WalletError

log = logging.getLogger(__name__)
DEMO_USERS = {user_id for user_id, _, _ in USERS}
GRAPH_PNG = Path(__file__).resolve().parents[1] / "graph" / "graph.png"


class ChatRequest(BaseModel):
    thread_id: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=4000)


class ConfirmRequest(BaseModel):
    thread_id: str = Field(min_length=1, max_length=64)
    draft_id: str
    approve: bool
    acknowledge_risk: bool = False
    device_id: str = Field(default="", max_length=64)
    signature: str = Field(default="", max_length=256)  # hex Ed25519 signature from the device


class DeviceRequest(BaseModel):
    public_key: str = Field(min_length=64, max_length=64)  # hex Ed25519 public key


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    setup_logging(settings.log_level)
    if not settings.chunks_path.exists():
        log_event(log, "auto_ingest", reason="no chunk index yet")
        ingest(settings)
    app.state.settings = settings
    app.state.runtime = build_runtime(settings) if settings.llm_configured else None
    if app.state.runtime is None:
        log.warning("LLM not configured: /chat will return 503 until LLM_API_KEY/LLM_MODEL are set")
    elif not GRAPH_PNG.exists():
        try:  # renders via mermaid.ink, so a network failure must not stop startup
            app.state.runtime.graph.get_graph().draw_mermaid_png(output_file_path=str(GRAPH_PNG))
        except Exception as exc:
            log.warning("could not render %s: %s", GRAPH_PNG, exc)
    yield
    if app.state.runtime is not None:
        app.state.runtime.close()


app = FastAPI(title="Sidekick-VN", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def trace_requests(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    trace_id = request.headers.get("X-Trace-Id") or uuid.uuid4().hex[:16]
    token = trace_id_var.set(trace_id)
    started = time.perf_counter()
    try:
        response = await call_next(request)
    finally:
        trace_id_var.reset(token)
    response.headers["X-Trace-Id"] = trace_id
    log_event(
        log,
        "http",
        path=request.url.path,
        status=response.status_code,
        latency_ms=round((time.perf_counter() - started) * 1000),
        trace_id=trace_id,
    )
    return response


def _runtime(request: Request) -> AgentRuntime:
    runtime: AgentRuntime | None = request.app.state.runtime
    if runtime is None:
        raise HTTPException(503, "LLM is not configured: set LLM_API_KEY and LLM_MODEL")
    return runtime


def _user(x_user_id: str | None) -> str:
    user_id = x_user_id or "u001"
    if user_id not in DEMO_USERS:
        raise HTTPException(401, "Unknown user")
    return user_id


@app.post("/chat")
def chat(
    body: ChatRequest, request: Request, x_user_id: str | None = Header(default=None)
) -> dict[str, Any]:
    return _runtime(request).chat(_user(x_user_id), body.thread_id, body.message).to_dict()


@app.post("/confirm")
def confirm(
    body: ConfirmRequest, request: Request, x_user_id: str | None = Header(default=None)
) -> dict[str, Any]:
    try:
        result = _runtime(request).confirm(
            _user(x_user_id),
            body.thread_id,
            body.draft_id,
            body.approve,
            body.acknowledge_risk,
            device_id=body.device_id,
            signature=body.signature,
        )
    except ConfirmationError as exc:
        raise HTTPException(409, str(exc)) from exc
    return result.to_dict()


@app.post("/devices")
def register_device(
    body: DeviceRequest, request: Request, x_user_id: str | None = Header(default=None)
) -> dict[str, Any]:
    try:
        return _runtime(request).wallet.register_device(_user(x_user_id), body.public_key)
    except WalletError as exc:
        raise HTTPException(422, exc.message) from exc


@app.get("/users")
def users(request: Request) -> list[dict[str, Any]]:
    runtime: AgentRuntime | None = request.app.state.runtime
    out = []
    for user_id, name, _ in USERS:
        balance = runtime.wallet.get_balance(user_id)["balance_text"] if runtime else None
        out.append({"user_id": user_id, "name": name, "balance_text": balance})
    return out


@app.get("/health")
def health(request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    runtime: AgentRuntime | None = request.app.state.runtime
    return {
        "status": "ok",
        "llm_configured": runtime is not None,
        "model": settings.llm_model or None,
        "retrieval_mode": settings.retrieval_mode,
        "embedding_provider": settings.embedding_provider,
        "checkpointer": settings.checkpointer,
        "prompts": PromptRegistry(settings.prompts_dir).versions(),
    }
