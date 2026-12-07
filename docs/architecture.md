# Architecture and design decisions

This document explains what each part of Sidekick-VN does, why it was chosen over the
alternatives, what it costs, and how it is tested. The short version:

> **The LLM proposes, deterministic code validates and executes.** The model decides intent,
> wording and which tool to call. Code parses amounts, enforces limits, checks every number in the
> reply, and holds the only key that can move money.

## 1. Request lifecycle

```text
          ┌──────────── Streamlit UI (chat + confirmation card) ────────────┐
          │ POST /chat {thread_id, message}   POST /confirm {draft_id, sig} │
          └───────────────┬──────────────────────────────┬──────────────────┘
                          ▼                              ▼
                 FastAPI  ─  AgentRuntime (chat / confirm; holds no signing key)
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
the state and the API returns the card. The UI, playing the user's phone, signs the details on the
card with its device key; `/confirm` passes that signature through and resumes the graph with
`Command(resume=…)`. `execute` asks the wallet to commit, and the wallet commits only if the
signature verifies against the device's registered public key.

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
- **Tested by:** scripted-model graph tests (`tests/test_graph.py`) and the 25 agent tasks of the
  evaluation set (task success and pass^k).

### 2.3 One OpenAI-compatible model, behind a small `ChatModel` protocol

- **Why:** `sidekick/llm/client.py` adapts LangChain's `ChatOpenAI` to a two-method protocol
  (`chat`, `structured`), so one code path talks to OpenAI, Gemini's OpenAI layer, OpenRouter or a
  self-hosted vLLM server. Changing provider is a `.env` change. Every call is logged with
  tokens and latency; tests pass a scripted fake of the same protocol.
- **Alternatives:** the raw `openai` SDK (we used to write the tool-call plumbing ourselves); each
  provider's native SDK (locks the code to one vendor).
- **Cost:** structured output keeps its own `response_format` payload and repair loop rather than
  `with_structured_output`, which would force OpenAI's `strict` mode on providers that lack it.

### 2.4 Structured outputs: Pydantic schemas, JSON-schema mode, repair retries

- **Why:** the router decision and the grounded answer are read by code, so they must parse. The
  schema is generated from Pydantic, sent as `response_format=json_schema`, validated on return, and
  repaired up to twice with the validation error. `STRUCTURED_OUTPUT_MODE` switches to
  `json_object` or prompt-only for providers that lack schema support. If all attempts fail, the
  router falls back to a keyword heuristic rather than crashing.
- **Alternatives:** free text plus regex (fragile); constrained decoding (needs control of the
  inference server, e.g. vLLM).
- **Tested by:** the router and knowledge tracks of `evals/run.py`, which read the parsed outputs.

### 2.5 Retrieval: structure-aware chunks, BM25 with accent-free matching, optional dense, RRF

- **Chunking:** one chunk per `##` section of a help article, with a contextual header
  ("Article title > Section") prepended before indexing. Help articles are already organised by
  question, so a section is the natural unit to retrieve and to cite. Chunk ids are stable slugs
  (`hc-005#phi-rut-tien`), which makes citations and gold labels readable.
- **BM25 (`bm25s`, Lucene variant, k1=1.5, b=0.75):** exact terms matter in finance ("3.300đ",
  "Thông tư 41", "VietQR"), and the corpus is small, so an in-process library is simpler than a
  search engine. We pass our own tokens, so the Vietnamese handling below stays ours. Tokens are syllables plus adjacent-syllable bigrams, a cheap stand-in for Vietnamese word
  segmentation (pyvi and underthesea would add a dependency).
- **Accent-free shadow tokens:** many users type without diacritics. Documents are indexed with
  both forms; a query with no diacritics is matched against the accent-free form only. Measured
  effect on the 46 accent-free questions of the ablation: Hit@5 rises from **0.20 to 0.87**.
- **Dense vectors (optional, chosen in `.env`):** `EMBEDDING_PROVIDER=local` runs
  `AITeamVN/Vietnamese_Embedding` (bge-m3 fine-tuned on Vietnamese, 1024-d) on this machine with no
  API cost; `EMBEDDING_PROVIDER=gemini` calls `gemini-embedding-001` (retrieval task types for
  documents vs queries, 768-d Matryoshka truncation, L2-normalised); any OpenAI-compatible endpoint
  also works. Vectors are stored in Qdrant (embedded mode locally, server in Docker). Changing the
  embedder needs `ingest --rebuild`; the cache makes going back to a model used before free.
- **Embedding cache:** every vector is stored in `INDEX_DIR/embeddings.sqlite`, keyed by a hash of
  model, kind (document or query) and text. Re-ingesting an unchanged corpus and repeating a
  question cost no model call; only hashes are stored, not the query text.
- **Reciprocal rank fusion (k = 60):** merges the two rankings without calibrating BM25 scores
  against cosine similarities.
- **Reranking (optional, chosen in `.env`):** a cross-encoder reads query and passage together and
  rescores the top 20 fused candidates. `RERANKER=local` runs `thanhtantran/Vietnamese_Reranker`
  (a byte-identical copy of `AITeamVN/Vietnamese_Reranker`, bge-reranker-v2-m3 fine-tuned on
  Vietnamese; ~0.2 s per query on a laptop GPU). `RERANKER=vertex` calls the Vertex AI Ranking API
  (`semantic-ranker-default`); it needs the Discovery Engine API enabled and a service account with
  `discoveryengine.rankingConfigs.rank` (e.g. Discovery Engine Viewer). Scores are cached per
  (model, query, passage) in `INDEX_DIR/rerank.sqlite`. A transient failure keeps the fused order
  for that query; a permanent one (API disabled, no permission) switches the reranker off for the
  process and logs one error, so retrieval never breaks.
- **Measured** (one run; the 46 answerable questions and an accent-free copy of each; full study in
  [`evals/results/ablation/summary.md`](../evals/results/ablation/summary.md)):

  | Configuration | Accented Hit@1 / Hit@5 / MRR | No diacritics Hit@5 | ... with the router rewrite |
  | --- | --- | --- | --- |
  | BM25 only | 0.848 / 0.870 / 0.864 | 0.870 | 0.913 |
  | Gemini hybrid | 0.848 / 0.957 / 0.884 | 0.913 | 0.935 |
  | Local hybrid + local rerank | 0.891 / 0.978 / 0.935 | 0.543 | 0.978 |
  | Local hybrid + Vertex rerank | **1.000 / 1.000 / 1.000** | 0.913 | **1.000** |

  The local models collapse on text without diacritics (they were trained on accented text), but
  the router's standalone-query rewrite, which the app runs on every message, restores the
  diacritics and closes that gap. A perfect score on a small, author-written set is a ceiling, not a
  production estimate.
- **Temporal validity:** every chunk carries `effective_from`/`effective_to`. The superseded
  "cash top-up" policy (valid until 04/11/2025) is never returned today; measured leak rate 0.
- **Alternatives:** fixed-size chunks (break mid-answer), dense-only (misses exact amounts and
  regulation numbers), Elasticsearch/OpenSearch (heavy for 60 chunks).
- **Tested by:** offline retrieval track (Recall@1/5, MRR, by question type) and the retrieval
  ablation (`evals/ablation.py`).

### 2.6 Vietnamese text handling as its own module

- **Unicode NFC** and **one tone-mark style** ("hoá" → "hóa", "thuỷ" → "thủy"): the same word can be
  stored in several byte forms that never match; this is a classic silent retrieval bug.
- **Money parser:** the model passes the user's own words (`amount_text: "2 lít"`), and a
  deterministic parser converts them (lít/xị = 100.000đ, củ = 1.000.000đ, "1tr5" = 1.500.000đ,
  "1 triệu rưỡi", word numbers). It **refuses to guess**: "2 trăm" (200 or 200.000?), "2 lít xăng"
  (fuel) and two different amounts return nothing, and the agent asks. 40+ unit tests.
- **Why:** an LLM converting "2 lít" to a number is a probabilistic step in a money flow; a parser
  is exact, testable and free.

### 2.7 Mock wallet: SQLite ledger, two-phase transfers, device-signed approval

- **Two phases:** `prepare_transfer` (callable by the model) creates a pending draft and moves
  nothing. `commit` is not a tool at all; it is called by code after the user confirms.
- **Device-signed approval:** each device the user confirms on has an Ed25519 key pair; the wallet
  stores only the public key (`POST /devices`). On Confirm, the device signs the details the card
  shows (draft id, user, amount, recipient, bank, last 4 digits, note). The wallet rebuilds that
  message from its own draft record and verifies the signature before committing. The server, the
  agent and the model hold no key that can sign, so no model output can approve a transfer; a
  signature for one draft, for another user, or for details other than the wallet's, fails. This is
  why a prompt injection, even one that gets past every filter, cannot move money.
- **Demo shortcuts:** the Streamlit UI plays the phone (a real key would sit in the Secure Enclave
  or Android Keystore behind Face ID or a PIN), and device registration uses the same simulated
  login as every other endpoint (a real wallet would require eKYC or an OTP to enrol a device).
- **Business rules re-checked at commit:** balance, per-transaction limit (50 triệu, Ví Demo's own),
  monthly limit (100 triệu, from Thông tư 40/2024/TT-NHNN), red-flagged recipients need an explicit
  acknowledgement. Commits are idempotent: a retried request returns the same receipt.
- **Identity from the session:** tools are bound to the user when created; no tool takes a
  `user_id`. Conversation threads are namespaced by user, so one user cannot resume another's.
- **Why SQLite:** zero setup, transactional, enough for a mock.
- **Tested by:** `tests/test_wallet_and_tools.py` (forged signature, unknown device, wrong draft,
  altered details, another user's device, idempotency, limits) and `tests/test_graph.py`
  (approval without a device signature moves no money).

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
- **Alternatives:** a guard model or LLM judge on every turn (better recall, more latency and cost).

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
- **CI gate:** offline metrics must stay above `data/eval/thresholds.yaml`.
- **Honest limitation:** the author wrote this set, so it is optimistic. Questions written by other
  people and an LLM judge calibrated against human labels would give a more honest estimate.

## 3. Security model

| Threat | Defence | Residual risk |
| --- | --- | --- |
| Prompt injection asks to move money | Device signature required; no commit tool; input rules | None for money movement; the model can still say odd things, which guard_out limits |
| Model invents a fee or balance | Numeric consistency check, citations, abstention | Wrong words around correct numbers |
| User A reads user B's data | Identity from session; threads namespaced by user; no `user_id` tool argument | Demo authentication only |
| Transfer to a scam account | Red/yellow/green risk, extra acknowledgement for red | Risk list is static mock data |
| Double charge on retry | Idempotent commit keyed by draft | – |
| PII in logs | Masking before logging | Free-text names are not masked |

## 4. Known limitations

- BM25-only retrieval misses colloquial paraphrases (Hit@5 0.87 in the ablation); dense retrieval
  and a reranker close most of that gap.
- The router and answer quality depend on the chosen API model; no self-hosted model yet.
- The local embedder and reranker are weak on accent-free questions; no LLM judge, no tracing UI,
  no response caching or rate limiting (embeddings and rerank scores are cached).
- The numeric check rejects correct arithmetic done by the model.
- The evaluation set is small and written by the author.

See `docs/adr/` for the short decision records.
