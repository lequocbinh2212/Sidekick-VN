# ADR 0005 · SQLite for the mock ledger

- **Status:** accepted
- **Context:** the ledger is mock data, but it must be transactional and easy to reset per test.
- **Decision:** SQLite via the standard library, `:memory:` in tests and evaluation, a file in
  Docker. Postgres is used for LangGraph checkpoints only.
- **Consequences:** zero setup and fast isolated tests; single-writer limits are irrelevant at demo
  scale; a real wallet would be a separate service with its own database.
