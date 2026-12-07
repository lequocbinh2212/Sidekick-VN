# ADR 0001 · Explicit LangGraph state machine

- **Status:** accepted
- **Context:** the assistant moves money; behaviour must be predictable, testable and resumable
  after a pause for human confirmation or a crash.
- **Decision:** model the agent as a LangGraph `StateGraph` with fixed transitions. Free tool
  selection happens only inside the `act` node, capped at `MAX_TOOL_STEPS`. Use `interrupt()` for
  the confirmation and a Postgres checkpointer in deployment.
- **Consequences:** every path is unit-testable with a scripted model, at the cost of a small
  framework dependency.
