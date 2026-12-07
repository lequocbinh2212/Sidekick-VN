# Retrieval ablation

Which first stage, embedder and reranker work best for Sidekick-VN's Vietnamese help centre, and
at what cost. Nine experiments, 47 configuration runs, 4,700 scored question rows.

## Setup

- **Corpus:** 17 help-centre articles, 60 chunks (one per section, with a "Title > Section" header).
- **Questions:** the 50 written questions in `data/eval/knowledge.jsonl` plus an accent-free copy of
  every one: 100 items. 46 + 46 have gold passages; 4 + 4 are unanswerable.
- **Retrieval:** top 10; 20 candidates per retriever; RRF with k = 60; rerankers rescore the top 20
  fused candidates (except in the depth sweep).
- **Models:** embeddings `gemini-embedding-001` (768-d unless noted) or `AITeamVN/Vietnamese_Embedding`
  (1024-d, local GPU); rerankers Vertex AI `semantic-ranker-default@latest` or
  `thanhtantran/Vietnamese_Reranker` (local GPU); LLM `gemini-3.1-flash-lite`, temperature 0.
- **Hardware:** RTX 5060 Laptop GPU (8 GB).
- **Metrics:** Hit@k (any gold passage in the top k), R@k (share of gold passages in the top k),
  MRR@10. Unanswerable questions: abstain rate (nothing returned). Precision@k is omitted because it
  is fully determined by these (P@1 = Hit@1, P@5 = R@5 × gold passages ÷ 5).
- **Prices:** `evals/pricing.yaml`. "List $ / 1k q" is the cost of 1,000 questions without our
  local caches; Vertex is priced at a third-party-listed $1 per 1,000 queries (unverified, see
  section 8).
- **How much to trust a difference:** with 46 questions per variant, one question moves a score by
  2.2 points. Treat differences under about 5 points as noise. Bootstrap 95% intervals for MRR are in
  `summary.csv`.

## The experiments

Each experiment has its own report with every metric, token count and cost in `runs/<label>/`.
Configuration names are `<first stage>-<embedder>+<reranker>`; `uv run python -m evals.ablation
--list` describes them.

| # | Label | Question | Command (`uv run python -m evals.ablation …`) |
| --- | --- | --- | --- |
| E1 | [`core`](runs/core/report.md) | All 11 configurations, retrieval only | `--label core` |
| E2 | [`rewrite`](runs/rewrite/report.md) | Does the router's query rewrite help? | `--rewrite --label rewrite` |
| E3 | [`abstain`](runs/abstain/report.md) | Can a rerank-score threshold decline unanswerable questions? | `--configs hybrid-gemini+vertex,hybrid-local+local,hybrid-local+vertex,hybrid-gemini+local,bm25+vertex --abstain vertex=0.3 --abstain local=0.05 --label abstain` |
| E4 | [`generate`](runs/generate/report.md) | End to end: rewrite, retrieve, answer | `--rewrite --generate --configs bm25,hybrid-gemini,hybrid-local+local,hybrid-local+vertex,hybrid-gemini+vertex --label generate` |
| E5 | [`fresh`](runs/fresh/report.md) | Latency and cost with empty caches | `--fresh --configs dense-local,hybrid-local+local,hybrid-gemini+vertex,hybrid-local+vertex,bm25+vertex --label fresh` |
| E6 | [`rerank10`](runs/rerank10/report.md), [`rerank50`](runs/rerank50/report.md) | How many candidates to rerank | `RERANK_CANDIDATES=10` (or `50`) before `uv run`, then `--configs hybrid-local+local,hybrid-local+vertex,hybrid-gemini+vertex --label rerank10` |
| E6 | [`dim1536`](runs/dim1536/report.md), [`dim3072`](runs/dim3072/report.md) | Gemini embedding size | `EMBEDDING_DIM=1536` (or `3072`) before `uv run`, then `--configs dense-gemini,hybrid-gemini --label dim1536` |

E3's thresholds were chosen from E1's rerank scores. Run E1 first: it fills the embedding and rerank
caches, so most later experiments cost little.

## Headline findings

1. **The LLM rewrite fixes the accent-free problem for every configuration.** The router rewrote all
   50 accent-free questions back into accented Vietnamese ("Rut tien ve ngan hang co mat phi
   khong?" → "Rút tiền về ngân hàng có mất phí không?"). The app already runs this router call on
   every message, so the **rewrite numbers are the ones that predict the real app**.
2. **Best quality: hybrid retrieval + Vertex reranker.** With the rewrite: Hit@1 0.978, Hit@5 1.000,
   MRR 0.989 on both variants, and 100% correct answers end to end, with all 8 unanswerable questions
   declined. It costs one Vertex ranking query per question.
3. **Without the rewrite, the local models collapse on text without diacritics** (dense-local Hit@5
   0.413, local hybrid + local reranker 0.543), while Gemini embeddings stay robust (0.957).
4. **BM25's accent-free shadow tokens are essential:** without them, accent-free Hit@5 falls from
   0.870 to 0.196.
5. **Use the LLM to decline unanswerable questions, not a rerank-score threshold.** The LLM declined
   8 of 8 with no loss on answerable questions; the best Vertex threshold caught only 5 of 8 and
   cost 9–11 points of accent-free Hit@5.
6. **Defaults hold:** Gemini at 768 dimensions is as good as 1536 or 3072, and 20 rerank candidates
   is right for Vertex. The local reranker does better with 10.

## 1. All configurations, retrieval only (E1, `core`)

| Configuration | Accented Hit@1 | Hit@5 | MRR | No-diacritics Hit@1 | Hit@5 | MRR | List $ / 1k q |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bm25 | 0.848 | 0.870 | 0.864 | 0.826 | 0.870 | 0.842 | 0 |
| bm25-noshadow | 0.848 | 0.870 | 0.864 | 0.130 | 0.196 | 0.163 | 0 |
| dense-gemini | 0.935 | **1.000** | 0.967 | 0.804 | **0.957** | 0.871 | 0.002 |
| dense-local | 0.804 | 0.957 | 0.870 | 0.130 | 0.413 | 0.233 | 0 |
| hybrid-gemini | 0.848 | 0.957 | 0.884 | 0.826 | 0.913 | 0.863 | 0.002 |
| hybrid-local | 0.826 | 0.957 | 0.876 | 0.413 | 0.674 | 0.528 | 0 |
| hybrid-gemini+vertex | **1.000** | **1.000** | **1.000** | 0.804 | **0.957** | 0.862 | 1.002 |
| hybrid-local+local | 0.891 | 0.978 | 0.935 | 0.261 | 0.543 | 0.387 | 0 |
| hybrid-local+vertex | **1.000** | **1.000** | **1.000** | 0.761 | 0.913 | 0.830 | 1.000 |
| hybrid-gemini+local | 0.870 | 0.978 | 0.924 | 0.217 | 0.522 | 0.368 | 0.002 |
| bm25+vertex | 0.957 | 0.957 | 0.957 | 0.761 | 0.913 | 0.826 | 1.000 |

The local reranker helps on accented questions (+6.5 points Hit@1 over hybrid-local) but **hurts**
on accent-free ones: it scores almost every accent-free passage near 0, so it reorders noise.

## 2. With the LLM rewrite before retrieval (E2, `rewrite`)

Hit@1 / Hit@5 / MRR, without rewrite → with rewrite.

| Configuration | Accented | No diacritics | List $ / 1k q |
| --- | --- | --- | --- |
| bm25 | 0.848 / 0.870 / 0.864 → 0.848 / 0.957 / 0.883 | 0.826 / 0.870 / 0.842 → 0.870 / 0.913 / 0.889 | 0.142 |
| dense-gemini | 0.935 / 1.000 / 0.967 → 0.891 / 0.978 / 0.927 | 0.804 / 0.957 / 0.871 → 0.957 / 1.000 / 0.978 | 0.144 |
| dense-local | 0.804 / 0.957 / 0.870 → 0.783 / 0.978 / 0.857 | 0.130 / 0.413 / 0.233 → 0.848 / 1.000 / 0.908 | 0.142 |
| hybrid-gemini | 0.848 / 0.957 / 0.884 → 0.870 / 0.978 / 0.914 | 0.826 / 0.913 / 0.863 → 0.913 / 0.935 / 0.923 | 0.144 |
| hybrid-local | 0.826 / 0.957 / 0.876 → 0.848 / 0.935 / 0.889 | 0.413 / 0.674 / 0.528 → 0.870 / 0.935 / 0.902 | 0.142 |
| hybrid-local+local | 0.891 / 0.978 / 0.935 → 0.891 / 0.957 / 0.921 | 0.261 / 0.543 / 0.387 → **0.913 / 0.978 / 0.942** | 0.142 |
| hybrid-local+vertex | 1.000 / 1.000 / 1.000 → 0.978 / 1.000 / 0.989 | 0.761 / 0.913 / 0.830 → **0.978 / 1.000 / 0.989** | 1.142 |
| hybrid-gemini+vertex | 1.000 / 1.000 / 1.000 → 0.978 / 1.000 / 0.989 | 0.804 / 0.957 / 0.862 → **0.978 / 1.000 / 0.989** | 1.144 |
| bm25+vertex | 0.957 / 0.957 / 0.957 → 0.957 / 0.978 / 0.967 | 0.761 / 0.913 / 0.826 → 0.935 / 0.957 / 0.946 | 1.142 |

`bm25-noshadow` and `hybrid-gemini+local` follow the same pattern (see the CSV). The rewrite costs
361 input and 34 output tokens per question ($0.14 per 1,000). On accented questions it changes
little and sometimes costs a point, because rephrasing can move away from the article's wording.

## 3. End to end: rewrite, retrieve, answer (E4, `generate`)

| Configuration | Answer correct, accented | Answer correct, no diacritics | Unanswerable declined | LLM tokens per question, rewrite + answer (in / out) | List $ / 1k q |
| --- | --- | --- | --- | --- | --- |
| bm25 | 0.957 | 0.913 | 8 / 8 | 1,025 / 122 | 0.44 |
| hybrid-gemini | 0.978 | 0.935 | 8 / 8 | 1,026 / 123 | 0.44 |
| hybrid-local+local | 0.957 | 0.978 | 8 / 8 | 1,032 / 123 | 0.44 |
| hybrid-local+vertex | **1.000** | **1.000** | 8 / 8 | 1,024 / 125 | 1.44 |
| hybrid-gemini+vertex | **1.000** | **1.000** | 8 / 8 | 1,023 / 125 | 1.45 |

"Correct" means the answer contains every required fact (`must_include`) and does not decline.
Answer accuracy tracks retrieval Hit@5 almost exactly: when the right passage is in the top 5 the
model answers correctly, and when it is not, the model declines rather than guessing. The provider
reported **no cache hits and no reasoning tokens** through its OpenAI-compatible endpoint, so every
input token is priced as a cache miss (an upper bound).

## 4. Declining by rerank score (E3, `abstain`)

Thresholds chosen from E1's scores (Vertex 0.3, local 0.05), so this is an optimistic best case.

| Configuration | Unanswerable returned nothing (accented / no-diacritics) | Answerable Hit@5 before → after (accented; no-diacritics) |
| --- | --- | --- |
| hybrid-gemini+vertex | 3 of 4 / 2 of 4 | 1.000 → 1.000; 0.957 → 0.848 |
| hybrid-local+vertex | 3 of 4 / 2 of 4 | 1.000 → 1.000; 0.913 → 0.826 |
| bm25+vertex | 3 of 4 / 2 of 4 | 0.957 → 0.957; 0.913 → 0.826 |
| hybrid-local+local | 1 of 4 / 4 of 4 | 0.978 → 0.913; 0.543 → 0.022 |

Unanswerable questions still score up to 0.77 with Vertex, so no threshold separates them cleanly;
the local reranker's threshold wipes out accent-free questions. The LLM in E4 did better on all 8.

## 5. Reranker depth (E6, `rerank10` / `core` / `rerank50`)

Accented Hit@1 / MRR and no-diacritics Hit@1 / Hit@5, without rewrite.

| Configuration | 10 candidates | 20 (default) | 50 |
| --- | --- | --- | --- |
| hybrid-local+local | 0.913 / 0.940; 0.370 / 0.630 | 0.891 / 0.935; 0.261 / 0.543 | 0.870 / 0.924; 0.217 / 0.478 |
| hybrid-local+vertex | 0.978 / 0.978; 0.761 / 0.891 | 1.000 / 1.000; 0.761 / 0.913 | 1.000 / 1.000; 0.761 / 0.913 |
| hybrid-gemini+vertex | 0.978 / 0.978; 0.783 / 0.935 | 1.000 / 1.000; 0.804 / 0.957 | 1.000 / 1.000; 0.783 / 0.935 |

Vertex needs 20 (10 loses one accented question; 50 adds nothing and costs the same per query).
The weaker local reranker does better with fewer candidates to misorder.

## 6. Gemini embedding size (E6, `core` / `dim1536` / `dim3072`)

| Configuration | 768 | 1536 | 3072 |
| --- | --- | --- | --- |
| dense-gemini, accented Hit@1 / MRR | 0.935 / 0.967 | 0.935 / 0.967 | 0.935 / 0.967 |
| dense-gemini, no-diacritics Hit@1 / MRR | 0.804 / 0.871 | 0.826 / 0.880 | 0.848 / 0.893 |
| hybrid-gemini, accented Hit@1 / MRR | 0.848 / 0.884 | 0.848 / 0.880 | 0.848 / 0.883 |
| hybrid-gemini, no-diacritics Hit@1 / MRR | 0.826 / 0.863 | 0.848 / 0.868 | 0.848 / 0.870 |

The gains are 1–2 questions, within noise, and the price per token is the same. 768 stays.

## 7. Latency and cost with empty caches (E5, `fresh`)

| Configuration | Retrieval p50 / p95 | List $ / 1k questions |
| --- | --- | --- |
| dense-local | 13 / 14 ms | 0 |
| hybrid-local+local | 187 / 209 ms | 0 |
| bm25+vertex | 291 / 424 ms | 1.00 |
| hybrid-local+vertex | 368 / 433 ms | 1.00 |
| hybrid-gemini+vertex | 873 / 1,078 ms | 1.00 |

The Gemini figure includes a `count_tokens` call that is made only while measuring, so production
is somewhat faster. Latencies in the other experiments mostly come from cache and are not comparable.
One-time index build with Gemini: about 3,900 tokens ($0.0006).

## 8. What this study cost

Tokens and queries are counted from what each API reported per request; dollar figures use
`evals/pricing.yaml`.

| Experiment | Gemini (LLM + embeddings) | Vertex ranking queries |
| --- | --- | --- |
| E1 core | < $0.001 | 237 |
| E2 rewrite | $0.014 (100 rewrites) | 198 |
| E3 abstain | 0 (all cached) | 0 |
| E4 generate | $0.164 (100 rewrites, 500 answers) | 0 (cached) |
| E5 fresh | $0.001 | 298 |
| E6 rerank depth 10 / 50 | 0 / 0 | 0 / 194 |
| E6 Gemini 1536 / 3072 | $0.001 / $0.001 | 0 |
| **Total** | **≈ $0.18** | **927** |

- **Gemini: ≈ $0.18**, which matches the provider's bill for these runs. LLM tokens come from the
  `usage` field of every response; embedding tokens from Gemini's free `count_tokens` endpoint. The
  provider reported no cache hits and no reasoning tokens. On a free-tier key these calls cost nothing.
- **Vertex AI: 927 ranking queries.** Google's price page could not be read; at the third-party
  listed $1 per 1,000 queries this would be about $0.93, but no such charge showed up in billing. Check
  Cloud Billing (Vertex AI Search / Discovery Engine) for the rate and any free allowance that applies
  to your account.
- In the `rewrite` and `generate` runs, the per-configuration billed cost (`config_billed_usd` in
  `summary.csv` and the cost tables of those two reports) counts the shared rewrite once per
  configuration. `config_billed_usd_excl_shared_rewrite` corrects that; the runner now records the
  shared rewrite once.

## 9. Recommendations

| Goal | Setting | Why |
| --- | --- | --- |
| Best answers | `EMBEDDING_PROVIDER=local`, `RERANKER=vertex` | 0.978 Hit@1 and 100% answer accuracy with the rewrite; free first stage, ~370 ms, 1 Vertex query per question |
| Free, on a GPU | `EMBEDDING_PROVIDER=local`, `RERANKER=local`, `RERANK_CANDIDATES=10` | 0.913 / 0.978 accent-free Hit@1 / Hit@5 with the rewrite (measured at 20 candidates; 10 did better in the depth sweep); $0; ~190 ms; needs ~4.4 GB GPU memory |
| No GPU | `EMBEDDING_PROVIDER=gemini`, `RERANKER=none` | robust without diacritics even without the rewrite; ~$0.002 / 1k questions |

In every setting: keep the router's standalone-query rewrite, BM25 shadow tokens, 768-d Gemini
embeddings and 20 Vertex candidates, and let the LLM decline unanswerable questions.

## Limits

- The questions and corpus were written by the project author and are small, so near-perfect
  scores are a ceiling, not a production estimate. Questions written by other people would give a
  more honest estimate.
- Only 4 unanswerable questions (8 with copies): abstention results are indicative only.
- One run per experiment; the LLM rewrite and answers can vary slightly between runs.

## Files in this folder

- `summary.csv`: one row per experiment × configuration × variant (94 rows). Metrics with MRR
  confidence intervals, tokens, billed and list cost, latency.
- `runs/<label>/report.md`: the full report of one experiment, with its exact options on line 3.
- `runs/<label>/items.csv`: one row per scored question (4,700 rows in all). The query actually
  used, top 5 passages, metrics, rerank score, tokens, cost, and the LLM answer where generated.
