"""Agent state. `history` persists across turns (via the checkpointer); the rest is per turn."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class AgentState(TypedDict, total=False):
    # persisted across turns: user and assistant messages only (no tool chatter)
    history: Annotated[list[dict[str, Any]], operator.add]
    user_id: str

    # per turn
    message: str  # normalised user message
    intent: str
    query: str  # standalone rewrite used for retrieval
    retrieved: list[dict[str, Any]]  # [{chunk_id, title, section, text}]
    claimed_citations: list[str]
    citations: list[str]
    tool_trace: list[dict[str, Any]]  # [{name, arguments, ok}]
    draft: dict[str, Any] | None
    risk: dict[str, Any] | None
    decision: dict[str, Any] | None
    receipt: dict[str, Any] | None
    reply: str
    context_texts: list[str]  # evidence the numeric-consistency check may rely on
    guard: dict[str, Any]
