# Retrieval ablation · `rerank10`

`{"questions": 100, "rewrite": false, "generate": false, "abstain": {}, "fresh_caches": false, "llm": "gemini-3.1-flash-lite", "prices": "evals/pricing.yaml", "label": "rerank10", "env": {"RERANK_CANDIDATES": "10"}}`

## Accented questions: answerable (46)

| Config | R@1 | R@5 | Hit@1 | Hit@5 | MRR [95% CI] |
| --- | --- | --- | --- | --- | --- |
| hybrid-gemini+vertex | 0.855 | 0.978 | 0.978 | 0.978 | 0.978 [0.913–1.000] |
| hybrid-local+local | 0.801 | 0.971 | 0.913 | 0.978 | 0.940 [0.870–0.989] |
| hybrid-local+vertex | 0.855 | 0.978 | 0.978 | 0.978 | 0.978 [0.913–1.000] |

## Accented questions: unanswerable (4)

| Config | Abstain rate (returns nothing) |
| --- | --- |
| hybrid-gemini+vertex | 0.000 |
| hybrid-local+local | 0.000 |
| hybrid-local+vertex | 0.000 |

## No diacritics: answerable (46)

| Config | R@1 | R@5 | Hit@1 | Hit@5 | MRR [95% CI] |
| --- | --- | --- | --- | --- | --- |
| hybrid-gemini+vertex | 0.670 | 0.928 | 0.783 | 0.935 | 0.848 [0.755–0.934] |
| hybrid-local+local | 0.315 | 0.572 | 0.370 | 0.630 | 0.497 [0.386–0.611] |
| hybrid-local+vertex | 0.649 | 0.862 | 0.761 | 0.891 | 0.817 [0.719–0.913] |

## No diacritics: unanswerable (4)

| Config | Abstain rate (returns nothing) |
| --- | --- |
| hybrid-gemini+vertex | 0.000 |
| hybrid-local+local | 0.000 |
| hybrid-local+vertex | 0.000 |

## Cost, tokens and latency (all 100 questions)

| Config | Embed tokens | Rerank queries | LLM in (hit / write / miss) | LLM out + reasoning | Billed USD | List USD / 1k q | p50 / p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hybrid-gemini+vertex | 1378 | 100 | 0 (0 / 0 / 0) | 0 + 0 | 0.00000 | 1.0021 | 112 / 132 |
| hybrid-local+local | 0 | 0 | 0 (0 / 0 / 0) | 0 + 0 | 0.00000 | 0.0000 | 0 / 0 |
| hybrid-local+vertex | 0 | 100 | 0 (0 / 0 / 0) | 0 + 0 | 0.00000 | 1.0000 | 0 / 0 |

One-time index build (embedding the corpus chunks):

- gemini: 3843 embedding tokens, billed $0.00000, list $0.00058
- local: 0 embedding tokens, billed $0.00000, list $0.00000
