# ADR 0001 · Explicit LangGraph state machine

- **Status:** accepted (Tier 1)
- **Context:** the assistant moves money; behaviour must be predictable, testable and resumable
  after a pause for human confirmation or a crash.
- **Decision:** model the agent as a LangGraph `StateGraph` with fixed transitions. Free tool
  selection happens only inside the `act` node, capped at `MAX_TOOL_STEPS`. Use `interrupt()` for
  the confirmation and a Postgres checkpointer in deployment.
- **Consequences:** every path is unit-testable with a scripted model; a small framework dependency;
  ablation A10 will measure the trade-off against a free ReAct loop.
