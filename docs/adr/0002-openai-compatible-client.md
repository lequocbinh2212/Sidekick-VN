# ADR 0002 · One OpenAI-compatible client for every model

- **Status:** accepted
- **Context:** the assistant should run on a hosted API (OpenAI, Gemini) or a self-hosted server
  (vLLM) without code changes, so models can be compared and swapped.
- **Decision:** a thin client over the OpenAI Chat Completions API, configured by `LLM_BASE_URL`
  and `LLM_MODEL`. Originally the raw `openai` SDK; now LangChain's `ChatOpenAI` behind the same
  two-method `ChatModel` protocol, which removes the hand-written tool-call plumbing.
- **Consequences:** provider changes are configuration; every call is logged with tokens and latency;
  the structured-output payload and repair loop stay ours, so no provider is forced into `strict`
  JSON-schema mode.
