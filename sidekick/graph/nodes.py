"""Graph nodes as plain functions over AgentState.

Kept free of LangGraph imports (except `interrupt` in `confirm`) so each node can be unit-tested
with a scripted fake model.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
from collections.abc import Callable
from typing import Any

from sidekick.config import Settings
from sidekick.guards.input_guard import check_input
from sidekick.guards.output_guard import check_citations, check_numbers, strip_citation_marks
from sidekick.guards.pii import mask_pii
from sidekick.llm.client import ChatModel, StructuredOutputError
from sidekick.llm.prompts import PromptRegistry
from sidekick.llm.schemas import Answer, RouterDecision
from sidekick.obs import log_event
from sidekick.retrieval.hybrid import HybridRetriever
from sidekick.tools.wallet_tools import WalletToolbox, tool_specs
from sidekick.vi.money import find_amounts
from sidekick.vi.normalize import normalize_text, strip_diacritics
from sidekick.wallet.service import WalletError, WalletService

from .state import AgentState

log = logging.getLogger(__name__)

OUT_OF_SCOPE_REPLY = (
    "Mình chỉ hỗ trợ các câu hỏi và giao dịch liên quan đến Ví Demo, và không tư vấn đầu tư. "
    "Bạn cần mình giúp gì về ví không?"
)
NUMBER_FALLBACK_REPLY = (
    "Mình chưa chắc chắn về con số trong câu trả lời nên không muốn đưa thông tin có thể sai. "
    'Bạn có thể hỏi lại cụ thể hơn, hoặc gõ "gặp nhân viên" để được hỗ trợ.'
)
TOOL_LOOP_FALLBACK_REPLY = (
    'Xin lỗi, mình chưa xử lý được yêu cầu này. Bạn có thể nói rõ hơn, hoặc gõ "gặp nhân viên".'
)
CANCELLED_REPLY = "Đã hủy lệnh chuyển tiền. Không có khoản tiền nào được chuyển."
_ACTION_HINTS = ("ck ", "so du", "chi tieu", "tieu bao nhieu", "giao dich cua")
# "chuyển" or unaccented "chuyen", not "chuyện" (story), "chuyến" (trip), "chuyên", "chuyền"
_TRANSFER_RE = re.compile(r"\bchuy(?:ển|en)\b")


class Nodes:
    def __init__(
        self,
        *,
        llm: ChatModel,
        retriever: HybridRetriever,
        wallet: WalletService,
        prompts: PromptRegistry,
        settings: Settings,
        today: Callable[[], dt.date] = dt.date.today,
    ) -> None:
        self.llm, self.retriever, self.wallet = llm, retriever, wallet
        self.prompts, self.settings, self.today = prompts, settings, today

    # --- helpers -----------------------------------------------------------------------------
    def _recent(self, state: AgentState) -> list[dict[str, Any]]:
        """Previous turns (excluding the current user message), trimmed to the window."""
        history = state.get("history", [])[:-1]
        return history[-2 * self.settings.history_turns :]

    # --- nodes -------------------------------------------------------------------------------
    def ingest(self, state: AgentState) -> dict[str, Any]:
        message = normalize_text(state["message"])
        return {
            "message": message,
            "intent": "",
            "query": message,
            "retrieved": [],
            "claimed_citations": [],
            "citations": [],
            "tool_trace": [],
            "draft": None,
            "risk": None,
            "decision": None,
            "receipt": None,
            "reply": "",
            "context_texts": [message],
            "guard": {},
            "history": [{"role": "user", "content": message}],
        }

    def guard_in(self, state: AgentState) -> dict[str, Any]:
        result = check_input(state["message"])
        if result.blocked:
            log_event(log, "input_blocked", category=result.category)
            return {
                "guard": {"input_blocked": True, "category": result.category},
                "reply": result.refusal,
            }
        return {"guard": {"input_blocked": False}}

    def route(self, state: AgentState) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": self.prompts.get("router").system},
            *self._recent(state),
            {"role": "user", "content": state["message"]},
        ]
        try:
            decision = self.llm.structured(messages, RouterDecision)
            return {
                "intent": decision.intent,
                "query": decision.standalone_query or state["message"],
            }
        except StructuredOutputError:
            plain = strip_diacritics(state["message"]).lower() + " "
            transfer = _TRANSFER_RE.search(state["message"].lower())
            intent = (
                "action"
                if find_amounts(plain) or transfer or any(h in plain for h in _ACTION_HINTS)
                else "knowledge"
            )
            log_event(log, "router_fallback", intent=intent)
            return {"intent": intent, "query": state["message"]}

    def answer(self, state: AgentState) -> dict[str, Any]:
        hits = self.retriever.retrieve(
            state["query"], top_k=self.settings.retrieval_top_k, as_of=self.today()
        )
        retrieved = [
            {
                "chunk_id": h.chunk.chunk_id,
                "title": h.chunk.title,
                "section": h.chunk.section,
                "text": h.chunk.text,
            }
            for h in hits
        ]
        context = (
            "\n\n".join(
                f"[{r['chunk_id']}] {r['title']} > {r['section']}\n{r['text']}" for r in retrieved
            )
            or "(không có đoạn nào phù hợp)"
        )
        system = self.prompts.get("answer").render(today=self.today().isoformat(), context=context)
        messages = [
            {"role": "system", "content": system},
            *self._recent(state)[-4:],
            {"role": "user", "content": state["message"]},
        ]
        try:
            result = self.llm.structured(messages, Answer)
        except StructuredOutputError:
            result = Answer(answer=NUMBER_FALLBACK_REPLY, citations=[], abstain=True)
        return {
            "retrieved": retrieved,
            "reply": strip_citation_marks(result.answer),
            "claimed_citations": result.citations,
            "context_texts": [*state.get("context_texts", []), context],
            "guard": {**state.get("guard", {}), "abstained": result.abstain},
        }

    def act(self, state: AgentState) -> dict[str, Any]:
        toolbox = WalletToolbox(self.wallet, state["user_id"])
        system = self.prompts.get("act").render(today=self.today().isoformat())
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            *self._recent(state),
            {"role": "user", "content": state["message"]},
        ]
        trace: list[dict[str, Any]] = []
        evidence: list[str] = []
        draft: dict[str, Any] | None = None
        reply = TOOL_LOOP_FALLBACK_REPLY

        for _ in range(self.settings.max_tool_steps):
            result = self.llm.chat(messages, tools=tool_specs())
            if not result.tool_calls:
                reply = result.content or TOOL_LOOP_FALLBACK_REPLY
                break
            messages.append(result.as_message())
            for call in result.tool_calls:
                output = toolbox.call(call.name, call.arguments)
                trace.append(
                    {
                        "name": call.name,
                        "arguments": call.arguments,
                        "ok": output.get("ok", False),
                        "error": output.get("error"),
                    }
                )
                evidence.append(json.dumps(output, ensure_ascii=False))
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(output, ensure_ascii=False),
                    }
                )
                if call.name == "prepare_transfer" and output.get("ok"):
                    draft = output
            if draft is not None:
                reply = (
                    f"Mình đã soạn lệnh chuyển {draft['amount_text']} cho {draft['recipient_name']}"
                    f" ({draft['bank']} ••••{draft['account_last4']}). "
                    "Bạn kiểm tra thông tin và bấm Xác nhận để chuyển nhé."
                )
                break

        log_event(log, "tool_loop", tools=[t["name"] for t in trace], drafted=draft is not None)
        return {
            "tool_trace": trace,
            "draft": draft,
            "reply": reply,
            "context_texts": [*state.get("context_texts", []), *evidence],
        }

    def converse(self, state: AgentState) -> dict[str, Any]:
        if state.get("intent") == "out_of_scope":
            return {"reply": OUT_OF_SCOPE_REPLY}
        messages = [
            {"role": "system", "content": self.prompts.get("converse").system},
            {"role": "user", "content": state["message"]},
        ]
        return {"reply": self.llm.chat(messages).content or "Chào bạn!"}

    def risk_check(self, state: AgentState) -> dict[str, Any]:
        draft = state["draft"] or {}
        return {"risk": self.wallet.check_recipient_risk(state["user_id"], draft["account_no"])}

    def confirm(self, state: AgentState) -> dict[str, Any]:
        """Pause the graph until the user answers the confirmation card.

        Nothing with side effects runs before `interrupt`: on resume, this node starts again from
        the top and `interrupt` returns the user's answer.
        """
        from langgraph.types import interrupt

        draft = state["draft"] or {}
        public_draft = {
            k: draft[k]
            for k in (
                "draft_id",
                "amount",
                "amount_text",
                "recipient_name",
                "bank",
                "account_last4",
                "note",
            )
        }
        decision: dict[str, Any] = interrupt(
            {"type": "confirm_transfer", "draft": public_draft, "risk": state.get("risk")}
        )
        if not decision.get("approved"):
            self.wallet.cancel(draft["draft_id"], state["user_id"])
            return {"decision": {"approved": False}, "reply": CANCELLED_REPLY}
        return {"decision": decision}

    def execute(self, state: AgentState) -> dict[str, Any]:
        draft, decision = state["draft"] or {}, state.get("decision") or {}
        try:
            receipt = self.wallet.commit(
                draft["draft_id"],
                state["user_id"],
                acknowledge_risk=bool(decision.get("acknowledge_risk")),
            )
        except WalletError as exc:
            return {
                "receipt": exc.to_dict(),
                "reply": f"Chưa chuyển được tiền: {exc.message}",
                "context_texts": [*state.get("context_texts", []), exc.message],
            }
        reply = (
            f"Đã chuyển {receipt['amount_text']} cho {receipt['recipient_name']}. "
            f"Số dư mới: {receipt['new_balance_text']}."
        )
        return {
            "receipt": receipt,
            "reply": reply,
            "context_texts": [
                *state.get("context_texts", []),
                json.dumps(receipt, ensure_ascii=False),
            ],
        }

    def guard_out(self, state: AgentState) -> dict[str, Any]:
        reply = state.get("reply", "")
        unsupported = check_numbers(reply, state.get("context_texts", []), self.today())
        retrieved_ids = [r["chunk_id"] for r in state.get("retrieved", [])]
        claimed = state.get("claimed_citations", [])
        invalid = check_citations(claimed, retrieved_ids)
        if unsupported:
            log_event(log, "unsupported_numbers", numbers=unsupported)
            reply = NUMBER_FALLBACK_REPLY
        return {
            "reply": mask_pii(reply),
            "citations": [c for c in dict.fromkeys(claimed) if c in retrieved_ids],
            "guard": {
                **state.get("guard", {}),
                "unsupported_numbers": unsupported,
                "invalid_citations": invalid,
            },
        }

    def respond(self, state: AgentState) -> dict[str, Any]:
        return {"history": [{"role": "assistant", "content": state.get("reply", "")}]}


# --- edges -------------------------------------------------------------------------------------
def after_guard_in(state: AgentState) -> str:
    return "respond" if state.get("guard", {}).get("input_blocked") else "route"


def after_route(state: AgentState) -> str:
    return {"knowledge": "answer", "action": "act"}.get(state.get("intent", ""), "converse")


def after_act(state: AgentState) -> str:
    return "risk_check" if state.get("draft") else "guard_out"


def after_confirm(state: AgentState) -> str:
    return "execute" if (state.get("decision") or {}).get("approved") else "respond"
