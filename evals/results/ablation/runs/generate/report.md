# Retrieval ablation · `generate`

`{"questions": 100, "rewrite": true, "generate": true, "abstain": {}, "fresh_caches": false, "llm": "gemini-3.1-flash-lite", "prices": "evals/pricing.yaml", "label": "generate", "env": {}}`

## Accented questions: answerable (46)

| Config | R@1 | R@5 | Hit@1 | Hit@5 | MRR [95% CI] |
| --- | --- | --- | --- | --- | --- |
| bm25 | 0.725 | 0.946 | 0.848 | 0.957 | 0.883 [0.796–0.961] |
| hybrid-gemini | 0.746 | 0.978 | 0.870 | 0.978 | 0.914 [0.841–0.978] |
| hybrid-gemini+vertex | 0.866 | 1.000 | 0.978 | 1.000 | 0.989 [0.967–1.000] |
| hybrid-local+local | 0.779 | 0.949 | 0.891 | 0.957 | 0.921 [0.850–0.982] |
| hybrid-local+vertex | 0.866 | 1.000 | 0.978 | 1.000 | 0.989 [0.967–1.000] |

## Accented questions: unanswerable (4)

| Config | Abstain rate (returns nothing) |
| --- | --- |
| bm25 | 0.000 |
| hybrid-gemini | 0.000 |
| hybrid-gemini+vertex | 0.000 |
| hybrid-local+local | 0.000 |
| hybrid-local+vertex | 0.000 |

| Config | LLM answer accuracy | LLM abstains on unanswerable |
| --- | --- | --- |
| bm25 | 0.957 | 1.000 |
| hybrid-gemini | 0.978 | 1.000 |
| hybrid-gemini+vertex | 1.000 | 1.000 |
| hybrid-local+local | 0.957 | 1.000 |
| hybrid-local+vertex | 1.000 | 1.000 |

## No diacritics: answerable (46)

| Config | R@1 | R@5 | Hit@1 | Hit@5 | MRR [95% CI] |
| --- | --- | --- | --- | --- | --- |
| bm25 | 0.746 | 0.902 | 0.870 | 0.913 | 0.889 [0.799–0.967] |
| hybrid-gemini | 0.790 | 0.935 | 0.913 | 0.935 | 0.923 [0.841–0.986] |
| hybrid-gemini+vertex | 0.866 | 1.000 | 0.978 | 1.000 | 0.989 [0.967–1.000] |
| hybrid-local+local | 0.801 | 0.971 | 0.913 | 0.978 | 0.942 [0.877–0.989] |
| hybrid-local+vertex | 0.866 | 1.000 | 0.978 | 1.000 | 0.989 [0.967–1.000] |

## No diacritics: unanswerable (4)

| Config | Abstain rate (returns nothing) |
| --- | --- |
| bm25 | 0.000 |
| hybrid-gemini | 0.000 |
| hybrid-gemini+vertex | 0.000 |
| hybrid-local+local | 0.000 |
| hybrid-local+vertex | 0.000 |

| Config | LLM answer accuracy | LLM abstains on unanswerable |
| --- | --- | --- |
| bm25 | 0.913 | 1.000 |
| hybrid-gemini | 0.935 | 1.000 |
| hybrid-gemini+vertex | 1.000 | 1.000 |
| hybrid-local+local | 0.978 | 1.000 |
| hybrid-local+vertex | 1.000 | 1.000 |

## Cost, tokens and latency (all 100 questions)

| Config | Embed tokens | Rerank queries | LLM in (hit / write / miss) | LLM out + reasoning | Billed USD | List USD / 1k q | p50 / p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bm25 | 0 | 0 | 102499 (0 / 0 / 102499) | 12222 + 0 | 0.04396 | 0.4396 | 0 / 1 |
| hybrid-gemini | 1613 | 0 | 102627 (0 / 0 / 102627) | 12336 + 0 | 0.04416 | 0.4440 | 115 / 142 |
| hybrid-gemini+vertex | 1613 | 100 | 102286 (0 / 0 / 102286) | 12521 + 0 | 0.04435 | 1.4459 | 115 / 147 |
| hybrid-local+local | 0 | 0 | 103152 (0 / 0 / 103152) | 12331 + 0 | 0.04428 | 0.4428 | 1 / 4 |
| hybrid-local+vertex | 0 | 100 | 102444 (0 / 0 / 102444) | 12477 + 0 | 0.04433 | 1.4433 | 1 / 3 |

One-time index build (embedding the corpus chunks):

- gemini: 3843 embedding tokens, billed $0.00000, list $0.00058
- local: 0 embedding tokens, billed $0.00000, list $0.00000
