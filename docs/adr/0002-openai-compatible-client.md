# ADR 0002 · One OpenAI-compatible client for every model

- **Status:** accepted (Tier 1)
- **Context:** Tier 1 uses a hosted API; Tier 2 adds a self-hosted vLLM server and compares models.
- **Decision:** a thin client over the OpenAI Chat Completions API, configured by `LLM_BASE_URL`
  and `LLM_MODEL`; no LangChain model wrappers.
- **Consequences:** provider changes are configuration; every call is logged with tokens and latency;
  we maintain ~40 lines of tool-call plumbing.
