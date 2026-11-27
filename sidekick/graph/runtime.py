"""The façade the API and the evaluator use: chat, confirm, and wiring of all dependencies."""

from __future__ import annotations

import datetime as dt
import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from sidekick.config import Settings
from sidekick.llm.client import ChatModel, OpenAICompatibleChat
from sidekick.llm.prompts import PromptRegistry
from sidekick.obs import log_event
from sidekick.retrieval.hybrid import HybridRetriever, build_retriever
from sidekick.wallet.approval import sign_approval
from sidekick.wallet.seed import ensure_seeded
from sidekick.wallet.service import WalletService

from .build import build_graph, make_checkpointer
from .nodes import Nodes

log = logging.getLogger(__name__)


@dataclass
class TurnResult:
    reply: str
    intent: str = ""
    citations: list[dict[str, str]] = field(default_factory=list)
    pending_confirmation: dict[str, Any] | None = None
    tools: list[str] = field(default_factory=list)
    guard: dict[str, Any] = field(default_factory=dict)
    latency_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ConfirmationError(ValueError):
    pass


class AgentRuntime:
    def __init__(
        self,
        graph: Any,
        wallet: WalletService,
        settings: Settings,
        closeables: list[Any] | None = None,
    ) -> None:
        self.graph, self.wallet, self.settings = graph, wallet, settings
        self._closeables = closeables or []

    @staticmethod
    def _config(user_id: str, thread_id: str) -> dict[str, Any]:
        # Namespacing by user means one user can never resume another user's thread.
        return {"configurable": {"thread_id": f"{user_id}:{thread_id}"}}

    def pending(self, user_id: str, thread_id: str) -> dict[str, Any] | None:
        snapshot = self.graph.get_state(self._config(user_id, thread_id))
        for task in getattr(snapshot, "tasks", ()):
            for item in getattr(task, "interrupts", ()):
                return dict(item.value)
        return None

    def _result(
        self, state: dict[str, Any], user_id: str, thread_id: str, started: float
    ) -> TurnResult:
        retrieved = {r["chunk_id"]: r for r in state.get("retrieved", [])}
        citations = [
            {"chunk_id": c, "title": retrieved[c]["title"], "section": retrieved[c]["section"]}
            for c in state.get("citations", [])
            if c in retrieved
        ]
        result = TurnResult(
            reply=state.get("reply", ""),
            intent=state.get("intent", ""),
            citations=citations,
            pending_confirmation=self.pending(user_id, thread_id),
            tools=[t["name"] for t in state.get("tool_trace", [])],
            guard=state.get("guard", {}),
            latency_ms=round((time.perf_counter() - started) * 1000),
        )
        log_event(
            log,
            "turn",
            intent=result.intent,
            tools=result.tools,
            pending=result.pending_confirmation is not None,
            latency_ms=result.latency_ms,
            guard=result.guard,
        )
        return result

    def chat(self, user_id: str, thread_id: str, message: str) -> TurnResult:
        started = time.perf_counter()
        stale = self.pending(user_id, thread_id)
        if stale:  # the user moved on instead of answering the card: cancel that draft
            self.wallet.cancel(stale["draft"]["draft_id"], user_id)
        state = self.graph.invoke(
            {"message": message, "user_id": user_id}, self._config(user_id, thread_id)
        )
        return self._result(state, user_id, thread_id, started)

    def confirm(
        self,
        user_id: str,
        thread_id: str,
        draft_id: str,
        approve: bool,
        acknowledge_risk: bool = False,
    ) -> TurnResult:
        """Called when the user taps Confirm or Cancel. Only here is an approval token minted."""
        from langgraph.types import Command

        started = time.perf_counter()
        pending = self.pending(user_id, thread_id)
        if not pending or pending["draft"]["draft_id"] != draft_id:
            raise ConfirmationError("No pending confirmation for this draft in this conversation.")
        decision: dict[str, Any] = {"approved": approve, "acknowledge_risk": acknowledge_risk}
        if approve:
            draft = self.wallet.get_draft(draft_id, user_id)
            decision["approval_token"] = sign_approval(
                self.settings.approval_secret,
                draft_id=draft_id,
                user_id=user_id,
                account_no=draft["account_no"],
                amount=draft["amount"],
            )
        state = self.graph.invoke(Command(resume=decision), self._config(user_id, thread_id))
        return self._result(state, user_id, thread_id, started)

    def close(self) -> None:
        for resource in self._closeables:
            resource.close()


def make_llm(settings: Settings) -> ChatModel:
    if not settings.llm_configured:
        raise RuntimeError("LLM is not configured: set LLM_API_KEY and LLM_MODEL in .env")
    return OpenAICompatibleChat(
        settings.llm_base_url,
        settings.llm_api_key,
        settings.llm_model,
        temperature=settings.llm_temperature,
        timeout_s=settings.llm_timeout_s,
        structured_mode=settings.structured_output_mode,
    )


def build_runtime(
    settings: Settings,
    *,
    llm: ChatModel | None = None,
    wallet: WalletService | None = None,
    retriever: HybridRetriever | None = None,
    checkpointer: Any = None,
    today: Any = dt.date.today,
) -> AgentRuntime:
    llm = llm or make_llm(settings)
    if wallet is None:
        wallet = WalletService(settings.wallet_db_path, settings.approval_secret, today=today)
        ensure_seeded(wallet)
    closeables: list[Any] = []
    if checkpointer is None:
        checkpointer, resource = make_checkpointer(settings.checkpointer, settings.postgres_uri)
        if resource is not None:
            closeables.append(resource)
    nodes = Nodes(
        llm=llm,
        retriever=retriever or build_retriever(settings),
        wallet=wallet,
        prompts=PromptRegistry(settings.prompts_dir),
        settings=settings,
        today=today,
    )
    return AgentRuntime(build_graph(nodes, checkpointer), wallet, settings, closeables)
