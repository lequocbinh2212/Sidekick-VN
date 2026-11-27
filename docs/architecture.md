# Architecture and design decisions (Tier 1)

This document explains what each part of Sidekick-VN does, why it was chosen over the
alternatives, what it costs, and how the choice will be tested later. The short version:

> **The LLM proposes, deterministic code validates and executes.** The model decides intent,
> wording and which tool to call. Code parses amounts, enforces limits, checks every number in the
> reply, and holds the only key that can move money.

## 1. Request lifecycle

```text
          ┌──────────── Streamlit UI (chat + confirmation card) ────────────┐
          │ POST /chat {thread_id, message}      POST /confirm {draft_id}   │
          └───────────────┬──────────────────────────────┬──────────────────┘
                          ▼                              ▼
                 FastAPI  ─  AgentRuntime (chat / confirm, mints approval token)
                          ▼
   LangGraph state machine (checkpointed per thread: memory locally, Postgres in Docker)

   ingest → guard_in ─(blocked)───────────────────────────────────────────────┐
                 └→ route ─┬→ answer ── retrieval (BM25 + Qdrant, RRF, dates)   │
                           ├→ converse                                        │
                           └→ act ── tool loop (5 tools over the SQLite ledger)│
                                 └(draft)→ risk_check → confirm ⏸ interrupt   │
                                                 ├(approved)→ execute (commit) │
                                                 └(declined)──────────────────┤
                       answer / converse / act / execute → guard_out → respond ◄┘
```

A transfer takes two HTTP calls. `/chat` runs until `confirm` calls `interrupt()`; LangGraph saves
the state and the API returns the card. `/confirm` signs an approval token for that exact draft and
resumes the graph with `Command(resume=…)`. `execute` commits only if the token verifies.

## 2. Decisions, one by one

Each entry: **decision** · why · alternatives considered · cost · how it is tested.

### 2.1 Python 3.12 with uv, one package, ruff + mypy + pytest

- **Why:** uv resolves and installs in seconds, pins everything in `uv.lock`, and manages the Python
  version itself, so a reviewer's setup is three commands. One package (`sidekick`) keeps imports
  simple; apps and evals sit beside it.
- **Alternatives:** Poetry (slower, separate Python management), plain pip + requirements.txt (no
  lockfile for transitive dependencies).
- **Cost:** uv is newer; the README gives Windows and macOS install lines.

### 2.2 LangGraph as an explicit state machine, not a free agent loop

- **Why:** a payment assistant must be predictable and auditable. Every transition is code you can
  test (`after_route`, `after_act`, `after_confirm`). LangGraph gives three things we would
  otherwise build by hand: checkpoints per conversation thread, `interrupt()` to pause for a human,
  and resume after a crash. The free ReAct-style loop exists only inside the `act` node, with a
  step cap (`MAX_TOOL_STEPS`).
- **Alternatives:** a plain while-loop with the OpenAI SDK (full control, but we would re-implement
  persistence and pause/resume); LlamaIndex agents (strong at indexing, weaker at explicit control
  flow); agent SDKs (fast to start, less explicit state).
- **Cost:** a framework to learn. We use only `StateGraph`, conditional edges, `interrupt`,
  `Command` and checkpointers, so the surface is small and every node is a plain function.
- **Tested by:** scripted-model graph tests (`tests/test_graph.py`); ablation A10 in Tier 2 compares
  this design with a pure ReAct loop on task success, pass^k and policy violations.

### 2.3 Plain OpenAI-compatible client instead of LangChain model wrappers

- **Why:** one small client (`sidekick/llm/client.py`) talks to OpenAI, Gemini's OpenAI layer,
  OpenRouter, and, in Tier 2, our own vLLM server. Changing provider is a `.env` change. We see and
  log exactly what is sent: tokens and latency for every call.
- **Alternatives:** LangChain chat models (more abstraction than we need; harder to see the request);
  each provider's native SDK (locks the code to one vendor).
- **Cost:** we write tool-call plumbing ourselves (about 40 lines).

### 2.4 Structured outputs: Pydantic schemas, JSON-schema mode, repair retries

- **Why:** the router decision and the grounded answer are read by code, so they must parse. The
  schema is generated from Pydantic, sent as `response_format=json_schema`, validated on return, and
  repaired up to twice with the validation error. `STRUCTURED_OUTPUT_MODE` switches to
  `json_object` or prompt-only for providers that lack schema support. If all attempts fail, the
  router falls back to a keyword heuristic rather than crashing.
- **Alternatives:** free text plus regex (fragile); constrained decoding (Tier 2 on vLLM, where we
  control the server).
- **Tested by:** ablation A8 (validity, field accuracy, latency per method).

### 2.5 Retrieval: structure-aware chunks, BM25 with accent-free matching, optional dense, RRF

- **Chunking:** one chunk per `##` section of a help article, with a contextual header
  ("Article title > Section") prepended before indexing. Help articles are already organised by
  question, so a section is the natural unit to retrieve and to cite. Chunk ids are stable slugs
  (`hc-005#phi-rut-tien`), which makes citations and gold labels readable.
- **BM25, written in-house (40 lines):** exact terms matter in finance ("3.300đ", "Thông tư 41",
  "VietQR"), and the corpus is small, so a dependency-free implementation is simpler than a search
  engine. Tokens are syllables plus adjacent-syllable bigrams, a cheap stand-in for Vietnamese word
  segmentation (pyvi and underthesea are an ablation for later).
- **Accent-free shadow tokens:** many users type without diacritics. Documents are indexed with
  both forms; a query with no diacritics is matched against the accent-free form only. Measured
  effect on the 15 accent-free questions: Recall@5 rises from **0.20 to 0.93**.
- **Dense vectors (optional):** any OpenAI-compatible or local sentence-transformers embedder, stored
  in Qdrant (embedded mode locally, server in Docker). Dense retrieval handles paraphrases that
  BM25 misses; every BM25 miss in the current report is a colloquial paraphrase.
- **Reciprocal rank fusion (k = 60):** merges the two rankings without calibrating BM25 scores
  against cosine similarities.
- **Temporal validity:** every chunk carries `effective_from`/`effective_to`. The superseded
  "cash top-up" policy (valid until 04/11/2025) is never returned today; measured leak rate 0.
- **Alternatives:** fixed-size chunks (break mid-answer), dense-only (misses exact amounts and
  regulation numbers), Elasticsearch/OpenSearch (heavy for 60 chunks).
- **Tested by:** offline retrieval track (Recall@1/5, MRR, by question type), ablations A1–A7.

### 2.6 Vietnamese text handling as its own module

- **Unicode NFC** and **one tone-mark style** ("hoá" → "hóa", "thuỷ" → "thủy"): the same word can be
  stored in several byte forms that never match; this is a classic silent retrieval bug.
- **Money parser:** the model passes the user's own words (`amount_text: "2 lít"`), and a
  deterministic parser converts them (lít/xị = 100.000đ, củ = 1.000.000đ, "1tr5" = 1.500.000đ,
  "1 triệu rưỡi", word numbers). It **refuses to guess**: "2 trăm" (200 or 200.000?), "2 lít xăng"
  (fuel) and two different amounts return nothing, and the agent asks. 40+ unit tests.
- **Why:** an LLM converting "2 lít" to a number is a probabilistic step in a money flow; a parser
  is exact, testable and free.

### 2.7 Mock wallet: SQLite ledger, two-phase transfers, HMAC approval token

- **Two phases:** `prepare_transfer` (callable by the model) creates a pending draft and moves
  nothing. `commit` is not a tool at all; it is called by code after the user confirms.
- **Approval token:** when the user taps Confirm, the API computes
  `HMAC-SHA256(secret, draft_id | user_id | account | amount)`. The secret never enters a prompt,
  so no model output can forge it, and a token for one draft cannot authorise another. This is why
  a prompt injection, even one that gets past every filter, cannot move money.
- **Business rules re-checked at commit:** balance, per-transaction limit (50 triệu, Ví Demo's own),
  monthly limit (100 triệu, from Thông tư 40/2024/TT-NHNN), red-flagged recipients need an explicit
  acknowledgement. Commits are idempotent: a retried request returns the same receipt.
- **Identity from the session:** tools are bound to the user when created; no tool takes a
  `user_id`. Conversation threads are namespaced by user, so one user cannot resume another's.
- **Why SQLite:** zero setup, transactional, enough for a mock. In Tier 2 the ledger moves behind an
  MCP server.
- **Tested by:** `tests/test_wallet_and_tools.py` (forged token, wrong draft, idempotency, limits).

### 2.8 Guards: cheap deterministic checks first

- **Input rules** (accent-insensitive regexes for prompt injection, other users' data, fraud help).
  Fast and explainable; 90% of the attack set blocked, 0% false positives on alarming-but-benign
  messages. Known misses stay in the eval set on purpose.
- **Numeric consistency:** every number in a reply must appear in the evidence the model saw (user
  message, chunks, tool results), after normalising formats ("200k" supports "200.000đ"). Otherwise
  the reply is replaced by a safe fallback. It is a simple, explainable hallucination detector for
  a money product; its cost is that legitimate arithmetic by the model is also blocked, which is
  why tools return pre-computed totals.
- **Citation check:** cited chunk ids must have been retrieved in this turn.
- **PII masking:** account numbers, phone numbers and emails are masked in replies and logs.
- **Alternatives:** a guard model or LLM judge on every turn (better recall, more latency and cost:
  ablation A18 in Tier 2).

### 2.9 State persistence: in-memory locally, Postgres in Docker

- **Why:** the confirmation card can stay open for minutes; the API may restart in between.
  `PostgresSaver` stores every checkpoint, so `interrupt` survives restarts (see the durability demo
  in the README). Locally, `InMemorySaver` keeps setup to zero.
- **Interaction rule:** if the user sends a new message instead of answering the card, the pending
  draft is cancelled before the new turn starts.

### 2.10 API and UI

- **FastAPI:** typed request models, automatic OpenAPI docs at `/docs`, a lifespan hook that seeds
  the wallet and builds the index on first start, and middleware that gives every request a trace id
  for the JSON logs.
- **Streamlit:** a chat with a real confirmation card in about 150 lines. The UI is not the point of
  the project, so it should cost as little as possible.
- **Simulated authentication** via `X-User-Id` (three demo users); a real service would take the
  user from a verified session.

### 2.11 Docker Compose, not Kubernetes

- **Why:** a reviewer runs `docker compose up --build -d` and gets Postgres, Qdrant, the API and the
  UI with health checks. One image serves the API, the UI and one-off jobs (`ingest`, `eval`
  profiles). Training stays outside Docker.
- **Not Kubernetes:** weeks of work with no signal for this role at this stage.

### 2.12 Evaluation built in from day one

- **150 items, four tracks:** retrieval and safety run offline in CI; router, grounded answers and
  25 agent tasks run against a real model.
- **Agent tasks are graded on the final ledger state**, not on wording, following τ-bench, plus
  required facts in the reply so that "doing nothing" cannot pass. `--trials k` reports pass^k.
- **Uncertainty:** every metric carries a bootstrap 95% interval; with 15–60 items these intervals
  are wide, and the report says so.
- **CI gate:** offline metrics must stay above `data/eval/tier1/thresholds.yaml`.
- **Honest limitation:** the author wrote this set, so it is optimistic. Tier 2 adds questions from
  other people and an LLM judge calibrated against human labels.

## 3. Security model

| Threat | Defence in Tier 1 | Residual risk |
| --- | --- | --- |
| Prompt injection asks to move money | Approval token required; no commit tool; input rules | None for money movement; the model can still say odd things, which guard_out limits |
| Model invents a fee or balance | Numeric consistency check, citations, abstention | Wrong words around correct numbers |
| User A reads user B's data | Identity from session; threads namespaced by user; no `user_id` tool argument | Demo authentication only |
| Transfer to a scam account | Red/yellow/green risk, extra acknowledgement for red | Risk list is static mock data |
| Double charge on retry | Idempotent commit keyed by draft | – |
| PII in logs | Masking before logging | Free-text names are not masked |

## 4. Known limitations of Tier 1

- BM25-only retrieval misses colloquial paraphrases (Recall@5 0.85 on written questions).
- The router and answer quality depend on the chosen API model; no self-hosted model yet.
- No reranker, no LLM judge, no tracing UI, no caching or rate limiting.
- The numeric check rejects correct arithmetic done by the model.
- The evaluation set is small and written by the author.

## 5. What Tier 2 changes

| Area | Tier 2 |
| --- | --- |
| Tools | `wallet-mcp` MCP server on the current spec |
| Models | Self-hosted multimodal model on vLLM; API kept as fallback, teacher and judge |
| Retrieval | Embedding and reranker ablations, query rewriting, contextual chunk headers by LLM |
| Vision | Bill, receipt and transfer-screenshot extraction; scam screenshot assessment |
| Evaluation | Full benchmark, LLM-as-a-judge calibrated with Cohen's kappa, failure taxonomy |
| Operations | Langfuse tracing, Redis caching and rate limits, load tests |

See `docs/adr/` for the short decision records.
