"""Wire the nodes into a LangGraph state machine.

ingest → guard_in ─(blocked)──────────────────────────────────────────────┐
              └→ route → answer ───────────────────────────→ guard_out → respond
                      → converse ──────────────────────────↗
                      → act ─(no draft)────────────────────↗
                           └(draft)→ risk_check → confirm ─(approved)→ execute ↗
                                                     └(declined)──────────────→ respond
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from .nodes import Nodes, after_act, after_confirm, after_guard_in, after_route
from .state import AgentState


def build_graph(nodes: Nodes, checkpointer: Any) -> Any:
    g = StateGraph(AgentState)
    for name in (
        "ingest",
        "guard_in",
        "route",
        "answer",
        "act",
        "converse",
        "risk_check",
        "confirm",
        "execute",
        "guard_out",
        "respond",
    ):
        g.add_node(name, getattr(nodes, name))

    g.add_edge(START, "ingest")
    g.add_edge("ingest", "guard_in")
    g.add_conditional_edges("guard_in", after_guard_in, ["route", "respond"])
    g.add_conditional_edges("route", after_route, ["answer", "act", "converse"])
    g.add_edge("answer", "guard_out")
    g.add_edge("converse", "guard_out")
    g.add_conditional_edges("act", after_act, ["risk_check", "guard_out"])
    g.add_edge("risk_check", "confirm")
    g.add_conditional_edges("confirm", after_confirm, ["execute", "respond"])
    g.add_edge("execute", "guard_out")
    g.add_edge("guard_out", "respond")
    g.add_edge("respond", END)
    return g.compile(checkpointer=checkpointer)


def make_checkpointer(kind: str, postgres_uri: str = "") -> tuple[Any, Any]:
    """Return (checkpointer, closeable resource or None)."""
    if kind == "postgres":
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        # autocommit is required by setup(); dict rows are what the saver expects
        pool: Any = ConnectionPool(
            conninfo=postgres_uri,
            max_size=10,
            open=True,
            kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        )
        saver = PostgresSaver(pool)
        saver.setup()  # creates checkpoint tables on first run
        return saver, pool
    from langgraph.checkpoint.memory import InMemorySaver

    return InMemorySaver(), None
